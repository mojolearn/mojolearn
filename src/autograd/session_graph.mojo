# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GraphIR AS A STATE OF THE C LIBRARY (lane nn1b, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.1 row
importers.onnx.read, 8 row 62.3). `mojolearn.importers.onnx.read(path)` answers a GraphIR (bindings/mojolearn/
importers/_graph.py :85: opset, inputs, outputs, nodes, initializers, source) built by the reader door
(bindings/autograd_reader_frontend_pyapi_door.mojo `reader_read` :194-249) from the Mojo reader's metadata words
(autograd/import_reader.mojo `onnx_info`, the layout in that module's docstring) and the reader's buffers
(`onnx_buffers`). Here the same walk is made ONCE, over typed values, when the state adopts the reader handle, and
its result kept as the state's attribute blocks:

  opset         an int64
  inputs        JSON [[name, dtype, [dim, ...]], ...]   (a symbolic axis is its name, a str: Python's tuple items)
  outputs       the same form
  nodes         JSON [{"op", "domain", "name", "inputs": [...], "outputs": [...], "attrs": {name: value}}, ...]
  initializers  JSON {name: tensor, ...}
  source        the model's path (text)

A TENSOR (an initializer, a tensor attribute) is {"name", "dtype", "shape": [...], "data": {"buffer": b, "start": s,
"stop": e}}: Python's TensorInfo, whose `data` is the memoryview `views[b][s:e]` of the reader's buffer b (the model
file, the reader's own bytes, or an external data file). Its bytes are read with the GraphIR method
`data_bytes(buffer, start, stop)` (one copy of exactly those bytes into the caller's dst or a RESULT field): the C
library has no memoryview, and a pointer into the reader's storage would outlive nothing that keeps it.

THE READER is lane NN2b2's (importers.onnx.read opens it with `onnx_read` and refuses a model the reader could not
read, in the reader door's words); this state ADOPTS the open handle (`session_member_graph_adopt`) and closes it
at its free (`onnx_close`), as the Python GraphIR's `_native` owner does. Dtype names are importers/_graph.py
ONNX_DTYPE's.

COST (Care): the walk and the JSON texts once per adoption (the door builds Python tuples and dicts once per read);
an attribute read exports a view of the kept text (no rebuild); `data_bytes` copies the asked range once. Serial by
nature: one model's metadata.
"""
from std.memory import UnsafePointer
from core.native_json_value import (
    JsonDoc, json_add_int, json_add_float, json_add_string, json_add_array, json_add_object, json_push, json_put,
    json_write,
)
from autograd.import_reader import onnx_info, onnx_buffers
from autograd.import_reader import DT_F32, DT_BOOL, dtype_name  # the words' dtypes (0 .. 6) and their names

#: autograd/import_reader.mojo ONNX_READ_MAGIC / ONNX_READ_VERSION (the door's `_header` :51)
comptime _MAGIC = 0x4f4e5852
comptime _VERSION = 1


struct GraphBlocks(Movable):
    """What a GraphIR state keeps (module note): the opset, the four JSON texts and the source (each UTF-8, NUL-ended:
    the TEXT form of an attribute export), the reader's buffer addresses and their byte sizes."""
    var opset: Int
    var texts: List[List[UInt8]]
    var buffers: List[Int]
    var sizes: List[Int]

    def __init__(out self):
        self.opset = 0
        self.texts = List[List[UInt8]]()
        self.buffers = List[Int]()
        self.sizes = List[Int]()


def _reader_dtype_name(code: Int) raises -> String:
    """The dtype name of a metadata word. The word is the READER's IR dtype (autograd/import_reader.mojo's layout:
    "dtype: 0 f32, 1 f16, 2 bf16, 3 f64, 4 i64, 5 i32, 6 bool"; `ir_dtype` already mapped the file's ONNX code), which
    the old reader door indexed its dtype names by (216b2387dc bindings/autograd_reader_frontend_pyapi_door.mojo:91
    `k_dtypes[c.take()]`), named by the reader's own `dtype_name`. Lane fix-round2b: this read the word as an ONNX
    TensorProto code (since 51795c5104, lane nn1b), so every float32 value (IR 0) was refused "KeyError: 0"
    (identity.cover2.onnx-read.import) and the other dtypes were misnamed. Audit of fix-round2b: the lane's own copy of
    the name table is gone (the reader's one table names the words), and the function no longer shares its name with
    the reader's `onnx_dtype_name`, which takes an ONNX code."""
    if code < DT_F32 or code > DT_BOOL:
        raise Error("RuntimeError: ONNX reader metadata names dtype " + String(code) + ", which is not a reader dtype")
    return dtype_name(code)


struct _Cursor(Movable):
    """The door's `_Cursor` (:26-47): the metadata words read in order, from word 3."""
    var words: List[Int]
    var strs: List[String]
    var floats: List[Float64]
    var at: Int

    def __init__(out self, var words: List[Int], var strs: List[String], var floats: List[Float64]):
        self.words = words^
        self.strs = strs^
        self.floats = floats^
        self.at = 3

    def take(mut self) raises -> Int:
        if self.at >= len(self.words):
            raise Error("RuntimeError: ONNX reader metadata is truncated")
        var value = self.words[self.at]
        self.at += 1
        return value

    def text(mut self) raises -> String:
        var index = self.take()
        if index < 0 or index >= len(self.strs):
            raise Error("RuntimeError: ONNX reader metadata is truncated")
        return self.strs[index].copy()


def _tuple_words(mut c: _Cursor, mut doc: JsonDoc, strings: Bool) raises -> Int:
    """The door's `_tuple_words` (:71): a counted list of ints, or of strings."""
    var out = json_add_array(doc)
    var count = c.take()
    for i in range(count):  # driver-loop: over graph metadata vector
        var item = c.take()
        if strings:
            if item < 0 or item >= len(c.strs):
                raise Error("RuntimeError: ONNX reader metadata is truncated")
            json_push(doc, out, json_add_string(doc, c.strs[item]))
        else:
            json_push(doc, out, json_add_int(doc, item))
    return out


def _tensor(mut c: _Cursor, mut doc: JsonDoc, sizes: List[Int]) raises -> Tuple[String, Int]:
    """The door's `_tensor` (:88): name, dtype, shape, then the data's buffer and [first, end) range."""
    var name = c.text()
    var dtype = _reader_dtype_name(c.take())
    var t = json_add_object(doc)
    json_put(doc, t, "name", json_add_string(doc, name))
    json_put(doc, t, "dtype", json_add_string(doc, dtype))
    json_put(doc, t, "shape", _tuple_words(c, doc, False))
    var buffer = c.take()
    var first = c.take()
    var end = c.take()
    if buffer < 0 or buffer >= len(sizes) or first < 0 or end < first or end > sizes[buffer]:
        raise Error("RuntimeError: ONNX reader tensor range lies outside its buffer")
    var data = json_add_object(doc)
    json_put(doc, data, "buffer", json_add_int(doc, buffer))
    json_put(doc, data, "start", json_add_int(doc, first))
    json_put(doc, data, "stop", json_add_int(doc, end))
    json_put(doc, t, "data", data)
    return (name^, t)


def _value(mut c: _Cursor, mut doc: JsonDoc) raises -> Int:
    """The door's `_value` (:101): (name, dtype, dims), a symbolic axis as its name."""
    var name = c.text()
    var dtype = _reader_dtype_name(c.take())
    var rank = c.take()
    var dims = json_add_array(doc)
    for i in range(rank):  # driver-loop: over graph value axes
        var symbolic = c.take()
        var value = c.take()
        if symbolic != 0:
            if value < 0 or value >= len(c.strs):
                raise Error("RuntimeError: ONNX reader metadata is truncated")
            json_push(doc, dims, json_add_string(doc, c.strs[value]))
        else:
            json_push(doc, dims, json_add_int(doc, value))
    var out = json_add_array(doc)
    json_push(doc, out, json_add_string(doc, name))
    json_push(doc, out, json_add_string(doc, dtype))
    json_push(doc, out, dims)
    return out


def _attribute(mut c: _Cursor, mut doc: JsonDoc, sizes: List[Int]) raises -> Int:
    """The door's `_attribute` (:114): float 1, int 2, text 3, tensor 4, floats 6, ints 7, texts 8, tensors else."""
    var kind = c.take()
    if kind == 1:
        var index = c.take()
        if index < 0 or index >= len(c.floats):
            raise Error("RuntimeError: ONNX reader metadata is truncated")
        return json_add_float(doc, c.floats[index])
    if kind == 2:
        return json_add_int(doc, c.take())
    if kind == 3:
        return json_add_string(doc, c.text())
    if kind == 4:
        return _tensor(c, doc, sizes)[1]
    if kind == 7 or kind == 8:
        return _tuple_words(c, doc, kind == 8)
    var values = json_add_array(doc)
    if kind == 6:
        var first = c.take()
        var end = c.take()
        if first < 0 or end < first or end > len(c.floats):
            raise Error("RuntimeError: ONNX reader metadata is truncated")
        for i in range(first, end):  # driver-loop: over float attribute metadata
            json_push(doc, values, json_add_float(doc, c.floats[i]))
    else:
        var count = c.take()
        for i in range(count):  # driver-loop: over tensor attribute metadata
            json_push(doc, values, _tensor(c, doc, sizes)[1])
    return values


def _text_bytes(doc: JsonDoc, root: Int) raises -> List[UInt8]:
    var out = List[UInt8]()
    json_write(doc, root, out)
    out.append(0)
    return out^


def _plain_bytes(text: String) -> List[UInt8]:
    var out = List[UInt8](capacity=text.byte_length() + 1)
    var bytes = text.as_bytes()
    for j in range(len(bytes)):  # small-loop(one path's bytes)
        out.append(bytes[j])
    out.append(0)
    return out^


def graph_blocks_of(reader: Int, source: String) raises -> GraphBlocks:
    """The door's `reader_read` walk (:207-246) over the reader's metadata, once: the state's blocks (module note).
    The reader must have read its model (status 0): onnx.read refuses any other status before it adopts."""
    var info = onnx_info(reader)
    var c = _Cursor(info.words.copy(), info.strs.copy(), info.floats.copy())
    if len(c.words) < 3 or c.words[0] != _MAGIC or c.words[1] != _VERSION:
        raise Error("RuntimeError: mojolearn: the ONNX reader has another word layout; rebuild the library")
    if c.words[2] != 0:
        raise Error("RuntimeError: mojolearn core: a GraphIR adopts a reader that read its model (status "
            + String(c.words[2]) + ")")
    var g = GraphBlocks()
    g.opset = c.take()
    g.buffers = onnx_buffers(reader)
    var count = c.take()
    if count != len(g.buffers):
        raise Error("RuntimeError: ONNX reader buffer table differs from graph metadata")
    for i in range(count):  # driver-loop: over native reader buffer ownership records
        _ = c.take()
        _ = c.take()
        g.sizes.append(c.take())
    var doc = JsonDoc()
    var inputs = json_add_array(doc)
    var input_count = c.take()
    for i in range(input_count):  # driver-loop: over graph input metadata
        json_push(doc, inputs, _value(c, doc))
    var outputs = json_add_array(doc)
    var output_count = c.take()
    for i in range(output_count):  # driver-loop: over graph output metadata
        json_push(doc, outputs, _value(c, doc))
    var nodes = json_add_array(doc)
    var node_count = c.take()
    for i in range(node_count):  # driver-loop: over graph node metadata
        var node = json_add_object(doc)
        json_put(doc, node, "op", json_add_string(doc, c.text()))
        json_put(doc, node, "domain", json_add_string(doc, c.text()))
        json_put(doc, node, "name", json_add_string(doc, c.text()))
        json_put(doc, node, "inputs", _tuple_words(c, doc, True))
        json_put(doc, node, "outputs", _tuple_words(c, doc, True))
        var attrs = json_add_object(doc)
        var attr_count = c.take()
        for j in range(attr_count):  # driver-loop: over one node's attributes
            var key = c.text()
            json_put(doc, attrs, key, _attribute(c, doc, g.sizes))
        json_put(doc, node, "attrs", attrs)
        json_push(doc, nodes, node)
    var initializers = json_add_object(doc)
    var init_count = c.take()
    for i in range(init_count):  # driver-loop: over initializer metadata, never tensor arithmetic
        var named = _tensor(c, doc, g.sizes)
        json_put(doc, initializers, named[0], named[1])
    g.texts.append(_text_bytes(doc, inputs))
    g.texts.append(_text_bytes(doc, outputs))
    g.texts.append(_text_bytes(doc, nodes))
    g.texts.append(_text_bytes(doc, initializers))
    g.texts.append(_plain_bytes(source))
    return g^


def graph_data_range(buffers: List[Int], sizes: List[Int], buffer: Int, start: Int, stop: Int) raises -> Tuple[Int, Int]:
    """(address, byte count) of bytes [start, stop) of the reader's buffer `buffer` (Python's views[buffer][start:
    stop]), refused in words outside it."""
    if buffer < 0 or buffer >= len(buffers):
        raise Error("IndexError: GraphIR has " + String(len(buffers)) + " buffers, not buffer " + String(buffer))
    if start < 0 or stop < start or stop > sizes[buffer]:
        raise Error("ValueError: GraphIR buffer " + String(buffer) + " holds " + String(sizes[buffer])
            + " bytes; [" + String(start) + ", " + String(stop) + ") lies outside it")
    if stop == start:
        return (0, 0)
    return (buffers[buffer] + start, stop - start)
