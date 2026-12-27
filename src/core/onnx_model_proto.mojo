# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ONNX MESSAGE PARSE: ModelProto, GraphProto, NodeProto, AttributeProto, ValueInfoProto and TensorProto as the
wire gives them (core/onnx_proto.mojo), decoded in full before any check, so a malformed file is refused before
anything else is said about it.

Two readers use it and nothing else parses ONNX: the neural graph reader (autograd/import_reader.mojo `_read_graph`,
which checks and interns the graph for the lowering) and the classical importer (core/onnx_ml_import.mojo, which maps
one `ai.onnx.ml` model node to an estimator's model file). Lane onnx-port (2026-12-10): the structs and `_raw_*`
functions below are MOVED UNCHANGED from autograd/import_reader.mojo:408-781 (its `_raw_model` is `onnx_raw_model`
here, the one public entry); the tensor and text readers at the end are new, for the classical importer. Every
function reads the file's bytes through a view its caller holds (lane w965, 2026-12-27): nothing here copies them.

Cost: once per file read (a model description: node and attribute lists, byte ranges); no tensor element is computed
on, and the classical tensor readers below decode an attribute's values once per import.
"""
# cpu-route: model file parsing. Everything here is the explicit input step before the runtime: it walks a file's
# description (names, dims, attribute lists, byte ranges) on the host.
from std.memory import bitcast
from core.checked_size import checked_count
from core.onnx_proto import (
    PB_FIXED32, PB_FIXED64, PB_LEN, PB_VARINT, PbField, PbFields, pb_f32, pb_packed_ints, pb_utf8, pb_u32,
)


# ------------------------------------------------------ raw wire messages --
# The messages as the wire gives them (importers' former _onnx_proto.py
# dicts), decoded in full before any check, so a malformed file is refused
# before anything else is said about it.

@fieldwise_init
struct RawTensor(Copyable, Movable):
    var name: String
    var data_type: Int
    var dims: List[Int]
    var has_raw: Bool
    var raw_off: Int
    var raw_n: Int
    var typed: List[PbField]  # occurrences of fields 4 5 6 7 10 11, in order
    var ext_keys: List[String]
    var ext_vals: List[String]
    var data_location: Int
    var segment: Bool

    @staticmethod
    def empty() -> RawTensor:
        return RawTensor(String(""), 0, List[Int](), False, 0, 0, List[PbField](), List[String](),
                         List[String](), 0, False)

    def has_typed(self, num: Int) -> Bool:
        for i in range(len(self.typed)):  # cpu-route: model file parsing (field occurrences)
            if self.typed[i].num == num:
                return True
        return False

    def ext(self, key: String, mut found: Bool) -> String:
        found = False
        for i in range(len(self.ext_keys)):  # cpu-route: model file parsing (external data entries)
            if self.ext_keys[i] == key:
                found = True
                return self.ext_vals[i]
        return String("")


@fieldwise_init
struct RawAttr(Copyable, Movable):
    var name: String
    var type: Int
    var ref_attr: Bool
    var has_f: Bool
    var f: Float32
    var has_i: Bool
    var i: Int
    var has_s: Bool
    var s_off: Int
    var s_n: Int
    var t: List[RawTensor]  # zero or one
    var floats: List[Float32]
    var ints: List[Int]
    var str_off: List[Int]
    var str_n: List[Int]
    var tensors: List[RawTensor]
    var has_graph: Bool
    var has_sparse: Bool
    var has_type_proto: Bool

    @staticmethod
    def empty() -> RawAttr:
        return RawAttr(String(""), 0, False, False, Float32(0), False, 0, False, 0, 0, List[RawTensor](),
                       List[Float32](), List[Int](), List[Int](), List[Int](), List[RawTensor](), False, False,
                       False)


@fieldwise_init
struct RawNode(Copyable, Movable):
    var op: String
    var domain: String
    var name: String
    var inputs: List[String]
    var outputs: List[String]
    var attrs: List[RawAttr]


# TypeProto kinds
comptime TK_UNKNOWN = 0
comptime TK_TENSOR = 1
comptime TK_SEQUENCE = 2
comptime TK_MAP = 3
comptime TK_OPTIONAL = 4
comptime TK_SPARSE = 5


def type_kind_name(k: Int) -> String:
    if k == TK_TENSOR:
        return "tensor"
    if k == TK_SEQUENCE:
        return "sequence"
    if k == TK_MAP:
        return "map"
    if k == TK_OPTIONAL:
        return "optional"
    if k == TK_SPARSE:
        return "sparse"
    return "unknown"


@fieldwise_init
struct RawVI(Copyable, Movable):
    var name: String
    var has_type: Bool
    var kind: Int
    var elem_type: Int
    var has_shape: Bool
    var dim_kind: List[Int]  # 0 neither, 1 dim_value, 2 dim_param
    var dim_val: List[Int]
    var dim_par: List[String]

    @staticmethod
    def empty() -> RawVI:
        return RawVI(String(""), False, TK_UNKNOWN, 0, False, List[Int](), List[Int](), List[String]())


@fieldwise_init
struct RawGraph(Copyable, Movable):
    var nodes: List[RawNode]
    var inits: List[RawTensor]
    var sparse: Int
    var inputs: List[RawVI]
    var outputs: List[RawVI]


@fieldwise_init
struct RawModel(Movable):
    var opset_domain: List[String]
    var opset_version: List[Int]
    var has_graph: Bool
    var graph: List[RawGraph]  # zero or one (the last graph field)


def _string_entry(buf: Span[UInt8, _], f: PbField, mut k: String, mut v: String) raises:
    """StringStringEntryProto -> (key, value)."""
    k = String("")
    v = String("")
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 1 and g.wt == PB_LEN:
            k = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 2 and g.wt == PB_LEN:
            v = pb_utf8(buf, g.off, g.n, False)


def _raw_tensor(buf: Span[UInt8, _], start: Int, end: Int) raises -> RawTensor:
    """TensorProto."""
    var t = RawTensor.empty()
    var it = PbFields(start, end)
    var f = PbField.empty()
    while it.next(buf, f):  # cpu-route: model file parsing (message fields)
        if f.num == 1:
            pb_packed_ints(buf, f, t.dims)
        elif f.num == 2 and f.wt == PB_VARINT:
            t.data_type = f.ival()
        elif f.num == 3:
            t.segment = True
        elif f.num == 8 and f.wt == PB_LEN:
            t.name = pb_utf8(buf, f.off, f.n, False)
        elif f.num == 9 and f.wt == PB_LEN:
            t.has_raw = True
            t.raw_off = f.off
            t.raw_n = f.n
        elif f.num == 4 or f.num == 5 or f.num == 6 or f.num == 7 or f.num == 10 or f.num == 11:
            t.typed.append(f)
        elif f.num == 13 and f.wt == PB_LEN:
            var k = String("")
            var v = String("")
            _string_entry(buf, f, k, v)
            var put = False
            for i in range(len(t.ext_keys)):  # cpu-route: model file parsing (external data entries)
                if t.ext_keys[i] == k:
                    t.ext_vals[i] = v
                    put = True
                    break
            if not put:
                t.ext_keys.append(k)
                t.ext_vals.append(v)
        elif f.num == 14 and f.wt == PB_VARINT:
            t.data_location = f.ival()
    return t^


def _raw_shape(buf: Span[UInt8, _], f: PbField, mut vi: RawVI) raises:
    """TensorShapeProto: one dim per field 1 (dim_value, dim_param or neither)."""
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (one field per axis)
        if g.num == 1 and g.wt == PB_LEN:
            var kind = 0
            var val = 0
            var par = String("")
            var it2 = PbFields(g.off, g.off + g.n)
            var h = PbField.empty()
            while it2.next(buf, h):  # cpu-route: model file parsing (message fields)
                if h.num == 1 and h.wt == PB_VARINT:
                    kind = 1
                    val = h.ival()
                elif h.num == 2 and h.wt == PB_LEN:
                    kind = 2
                    par = pb_utf8(buf, h.off, h.n, False)
            vi.dim_kind.append(kind)
            vi.dim_val.append(val)
            vi.dim_par.append(par)


def _raw_type(buf: Span[UInt8, _], f: PbField, mut vi: RawVI) raises:
    """TypeProto: the kind, and for a tensor its elem_type and shape."""
    vi.has_type = True
    vi.kind = TK_UNKNOWN
    vi.elem_type = 0
    vi.has_shape = False
    vi.dim_kind = List[Int]()
    vi.dim_val = List[Int]()
    vi.dim_par = List[String]()
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 1 and g.wt == PB_LEN:
            vi.kind = TK_TENSOR
            var it2 = PbFields(g.off, g.off + g.n)
            var h = PbField.empty()
            while it2.next(buf, h):  # cpu-route: model file parsing (message fields)
                if h.num == 1 and h.wt == PB_VARINT:
                    vi.elem_type = h.ival()
                elif h.num == 2 and h.wt == PB_LEN:
                    vi.has_shape = True
                    vi.dim_kind = List[Int]()
                    vi.dim_val = List[Int]()
                    vi.dim_par = List[String]()
                    _raw_shape(buf, h, vi)
        elif g.num == 4:
            vi.kind = TK_SEQUENCE
        elif g.num == 5:
            vi.kind = TK_MAP
        elif g.num == 9:
            vi.kind = TK_OPTIONAL
        elif g.num == 8:
            vi.kind = TK_SPARSE


def _raw_value_info(buf: Span[UInt8, _], f: PbField) raises -> RawVI:
    """ValueInfoProto."""
    var vi = RawVI.empty()
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 1 and g.wt == PB_LEN:
            vi.name = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 2 and g.wt == PB_LEN:
            _raw_type(buf, g, vi)
    return vi^


def _raw_attr(buf: Span[UInt8, _], f: PbField) raises -> RawAttr:
    """AttributeProto."""
    var a = RawAttr.empty()
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 1 and g.wt == PB_LEN:
            a.name = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 20 and g.wt == PB_VARINT:
            a.type = g.ival()
        elif g.num == 21 and g.wt == PB_LEN:
            a.ref_attr = pb_utf8(buf, g.off, g.n, False).byte_length() > 0
        elif g.num == 2 and g.wt == PB_FIXED32:
            a.has_f = True
            a.f = pb_f32(buf, g.off)
        elif g.num == 3 and g.wt == PB_VARINT:
            a.has_i = True
            a.i = g.ival()
        elif g.num == 4 and g.wt == PB_LEN:
            a.has_s = True
            a.s_off = g.off
            a.s_n = g.n
        elif g.num == 5 and g.wt == PB_LEN:
            a.t = List[RawTensor]()
            a.t.append(_raw_tensor(buf, g.off, g.off + g.n))
        elif g.num == 7:
            if g.wt == PB_FIXED32:
                a.floats.append(pb_f32(buf, g.off))
            elif g.wt == PB_LEN:
                if g.n % 4 != 0:
                    raise Error("packed floats not a multiple of 4 bytes")
                for k in range(g.n // 4):  # cpu-route: model file parsing (an attribute's float list)
                    a.floats.append(pb_f32(buf, g.off + 4 * k))
        elif g.num == 8:
            pb_packed_ints(buf, g, a.ints)
        elif g.num == 9 and g.wt == PB_LEN:
            a.str_off.append(g.off)
            a.str_n.append(g.n)
        elif g.num == 10 and g.wt == PB_LEN:
            a.tensors.append(_raw_tensor(buf, g.off, g.off + g.n))
        elif g.num == 6 or g.num == 11:
            a.has_graph = True
        elif g.num == 22 or g.num == 23:
            a.has_sparse = True
        elif g.num == 14 or g.num == 15:
            a.has_type_proto = True
    return a^


def _raw_node(buf: Span[UInt8, _], f: PbField) raises -> RawNode:
    """NodeProto."""
    var n = RawNode(String(""), String(""), String(""), List[String](), List[String](), List[RawAttr]())
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 1 and g.wt == PB_LEN:
            n.inputs.append(pb_utf8(buf, g.off, g.n, False))
        elif g.num == 2 and g.wt == PB_LEN:
            n.outputs.append(pb_utf8(buf, g.off, g.n, False))
        elif g.num == 3 and g.wt == PB_LEN:
            n.name = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 4 and g.wt == PB_LEN:
            n.op = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 7 and g.wt == PB_LEN:
            n.domain = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 5 and g.wt == PB_LEN:
            n.attrs.append(_raw_attr(buf, g))
    return n^


def _raw_graph(buf: Span[UInt8, _], f: PbField) raises -> RawGraph:
    """GraphProto (value_info is decoded, so a malformed one is refused, and dropped)."""
    var gr = RawGraph(List[RawNode](), List[RawTensor](), 0, List[RawVI](), List[RawVI]())
    var it = PbFields(f.off, f.off + f.n)
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.wt != PB_LEN:
            continue
        if g.num == 1:
            gr.nodes.append(_raw_node(buf, g))
        elif g.num == 2:
            _ = pb_utf8(buf, g.off, g.n, False)
        elif g.num == 5:
            gr.inits.append(_raw_tensor(buf, g.off, g.off + g.n))
        elif g.num == 15:
            gr.sparse += 1
        elif g.num == 11:
            gr.inputs.append(_raw_value_info(buf, g))
        elif g.num == 12:
            gr.outputs.append(_raw_value_info(buf, g))
        elif g.num == 13:
            _ = _raw_value_info(buf, g)
    return gr^


def onnx_raw_model(buf: Span[UInt8, _]) raises -> RawModel:
    """ModelProto (was autograd/import_reader.mojo `_raw_model`)."""
    var m = RawModel(List[String](), List[Int](), False, List[RawGraph]())
    var it = PbFields(0, len(buf))
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 8 and g.wt == PB_LEN:
            var dom = String("")
            var ver = 0
            var it2 = PbFields(g.off, g.off + g.n)
            var h = PbField.empty()
            while it2.next(buf, h):  # cpu-route: model file parsing (message fields)
                if h.num == 1 and h.wt == PB_LEN:
                    dom = pb_utf8(buf, h.off, h.n, False)
                elif h.num == 2 and h.wt == PB_VARINT:
                    ver = h.ival()
            m.opset_domain.append(dom)
            m.opset_version.append(ver)
        elif g.num == 7 and g.wt == PB_LEN:
            m.graph = List[RawGraph]()
            m.graph.append(_raw_graph(buf, g))
            m.has_graph = True
    return m^


# ------------------------------------------------ the classical importer's readers (lane onnx-port) --
# An `ai.onnx.ml` node's attribute values: a FLOAT / INT / STRING list, or a TENSOR (the `*_as_tensor` attributes of
# TreeEnsemble* opset 3 and of TreeEnsemble opset 5, which may hold float64 values). Each decodes one attribute once
# per import; a value outside what a classical model holds is refused in words naming the attribute.

#: ONNX TensorProto.DataType codes the classical readers take
comptime ONNX_FLOAT = 1
comptime ONNX_UINT8 = 2
comptime ONNX_INT8 = 3
comptime ONNX_INT32 = 6
comptime ONNX_INT64 = 7
comptime ONNX_STRING = 8
comptime ONNX_DOUBLE = 11


def onnx_model_metadata(buf: Span[UInt8, _], mut keys: List[String], mut values: List[String]) raises:
    """ModelProto.metadata_props (field 14, StringStringEntryProto): every (key, value) in file order. The one other
    top-level field the classical importer reads (the exporter writes its exact words there: core/onnx_ml_export.mojo);
    walked once per import."""
    var it = PbFields(0, len(buf))
    var g = PbField.empty()
    while it.next(buf, g):  # cpu-route: model file parsing (message fields)
        if g.num == 14 and g.wt == PB_LEN:
            var k = String("")
            var v = String("")
            _string_entry(buf, g, k, v)
            keys.append(k^)
            values.append(v^)


def onnx_text(buf: Span[UInt8, _], off: Int, n: Int) raises -> String:
    """The UTF-8 text in buf[off, off + n), strictly decoded (an attribute string, a class label)."""
    return pb_utf8(buf, off, n, False)


def _tensor_count(t: RawTensor) raises -> Int:
    """The element count its dims say (no dims: one scalar), refused when a dim is negative or the count is larger
    than any memory (lane w464, 2026-12-17: the product wrapped, and a wrapped count times the width could equal the
    raw bytes present, so the read loop below walked past them)."""
    return checked_count(t.dims, "an ONNX tensor's shape")


def onnx_tensor_reals(buf: Span[UInt8, _], t: RawTensor, what: String, mut dst: List[Float64]) raises:
    """Every element of a FLOAT or DOUBLE tensor as float64 (exact: a float32 widened, a float64 as stored), from its
    raw_data or its float_data / double_data fields, appended to `dst`. External data, segments and any other dtype
    are refused in words naming `what` (the attribute)."""
    if t.data_location == 1 or t.segment:
        raise Error(what + " is stored as external data or in segments, which a classical model import does not read")
    var count = _tensor_count(t)
    if t.data_type != ONNX_FLOAT and t.data_type != ONNX_DOUBLE:
        raise Error(what + " has ONNX data type " + String(t.data_type) + "; a float or double tensor is expected")
    var width = 4 if t.data_type == ONNX_FLOAT else 8
    if t.has_raw:
        if t.raw_n % width != 0 or t.raw_n // width != count:  # lane w464: count * width could wrap
            raise Error(what + " holds " + String(t.raw_n) + " raw bytes for " + String(count) + " values")
        for k in range(count):  # cpu-route: model file parsing (one attribute's values, once per import)
            var at = t.raw_off + width * k
            if width == 4:
                dst.append(Float64(pb_f32(buf, at)))
            else:
                var lo = UInt64(pb_u32(buf, at))
                var hi = UInt64(pb_u32(buf, at + 4))
                dst.append(bitcast[DType.float64](lo | (hi << UInt64(32))))
        return
    var start = len(dst)
    var field = 4 if width == 4 else 10
    for i in range(len(t.typed)):  # cpu-route: model file parsing (field occurrences)
        ref f = t.typed[i]
        if f.num != field:
            continue
        if width == 4:
            if f.wt == PB_FIXED32:
                dst.append(Float64(pb_f32(buf, f.off)))
            elif f.wt == PB_LEN and f.n % 4 == 0:
                for k in range(f.n // 4):  # cpu-route: model file parsing (packed float_data)
                    dst.append(Float64(pb_f32(buf, f.off + 4 * k)))
            else:
                raise Error(what + ": float_data in a wire form ONNX does not write")
        else:
            if f.wt == PB_FIXED64:
                var lo = UInt64(pb_u32(buf, f.off))
                var hi = UInt64(pb_u32(buf, f.off + 4))
                dst.append(bitcast[DType.float64](lo | (hi << UInt64(32))))
            elif f.wt == PB_LEN and f.n % 8 == 0:
                for k in range(f.n // 8):  # cpu-route: model file parsing (packed double_data)
                    var lo = UInt64(pb_u32(buf, f.off + 8 * k))
                    var hi = UInt64(pb_u32(buf, f.off + 8 * k + 4))
                    dst.append(bitcast[DType.float64](lo | (hi << UInt64(32))))
            else:
                raise Error(what + ": double_data in a wire form ONNX does not write")
    if len(dst) - start != count:
        raise Error(what + " holds " + String(len(dst) - start) + " values for its " + String(count) + " elements")


def onnx_tensor_ints(buf: Span[UInt8, _], t: RawTensor, what: String, mut dst: List[Int]) raises:
    """Every element of an INT64, INT32, UINT8 or INT8 tensor (TreeEnsemble's `nodes_modes` is uint8) as Int,
    appended to `dst`; external data and any other dtype refused in words naming `what`."""
    if t.data_location == 1 or t.segment:
        raise Error(what + " is stored as external data or in segments, which a classical model import does not read")
    var count = _tensor_count(t)
    var dt = t.data_type
    if dt != ONNX_INT64 and dt != ONNX_INT32 and dt != ONNX_UINT8 and dt != ONNX_INT8:
        raise Error(what + " has ONNX data type " + String(dt) + "; an integer tensor is expected")
    if t.has_raw:
        var width = 8 if dt == ONNX_INT64 else (4 if dt == ONNX_INT32 else 1)
        if t.raw_n % width != 0 or t.raw_n // width != count:  # lane w464: count * width could wrap
            raise Error(what + " holds " + String(t.raw_n) + " raw bytes for " + String(count) + " values")
        for k in range(count):  # cpu-route: model file parsing (one attribute's values, once per import)
            var at = t.raw_off + width * k
            if width == 8:
                var lo = UInt64(pb_u32(buf, at))
                var hi = UInt64(pb_u32(buf, at + 4))
                dst.append(Int(bitcast[DType.int64](lo | (hi << UInt64(32)))))
            elif width == 4:
                dst.append(Int(bitcast[DType.int32](pb_u32(buf, at))))
            elif dt == ONNX_INT8:
                dst.append(Int(bitcast[DType.int8](buf[at])))
            else:
                dst.append(Int(buf[at]))
        return
    var start = len(dst)
    var field = 7 if dt == ONNX_INT64 else 5  # int64_data, else int32_data (which also holds int8 / uint8)
    for i in range(len(t.typed)):  # cpu-route: model file parsing (field occurrences)
        if t.typed[i].num == field:
            pb_packed_ints(buf, t.typed[i], dst)
    if len(dst) - start != count:
        raise Error(what + " holds " + String(len(dst) - start) + " values for its " + String(count) + " elements")
