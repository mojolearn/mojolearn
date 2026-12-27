# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONNX READER AND ITS SHAPE RESOLUTION AGAINST THE OLD PYTHON READER (lane parity-tests, 2026-12-09).

Ported from the old package's bindings/mojolearn/tests/test_import_onnx.py and test_import_onnx_native.py (last at
e8b04101e1^), which compared the Mojo reader (autograd/import_reader.mojo) and resolution
(autograd/import_resolve.mojo), through the old package's internals, with the Python reader and resolution they
replaced, on every model file the tests wrote. The reader is core now, so the comparison is native over stored
fixtures (AGENTS.md "Testing is in Mojo"): tools/oracle/gen_onnx_reader.py ran the old Python reader and resolution
(kept as oracles under tools/oracle/) once, offline, on the same model files, and wrote what they said under
checks/native_tests/fixtures/onnx_reader/ (the fixture pack onnx_reader.tar):

  cases.txt                 `<id> <model path> <resolutions>` per case
  expect/<id>.read          the oracle's graph or refusal, as the generator's DIGEST
  expect/<id>.r<k>.shapes   resolution k's shapes argument (`<input> <rank> <dims...>` per line; empty: none)
  expect/<id>.r<k>          the oracle's resolution, as the DIGEST

This check reads each model through the core: `onnx_read`, the read refusal in the words every adapter raises
(autograd/import_refusal.mojo `onnx_reader_refusal`, the old importers.UnsupportedModel's for listed problems), the
graph the handle holds (opset, inputs and outputs, nodes in topological order with their attributes in dict order,
initializers with the FNV-1a 64 of their bytes through `onnx_buffers`), then `onnx_resolve` on every shapes argument
(shapes and dtypes in order, folded integers sorted by name, nodes without a rule, problems), renders them in the
DIGEST's words (tools/oracle/gen_onnx_reader.py docstring; the two change together) and compares text for text.
Covered: the eight shared fixtures (each on the open batch axis, two batch sizes, an unknown input, an empty, a
wrong-rank and a wrong-size shape), the refusals by opset, domain, dtype and all at once, typed fields and every
Constant form, the topological sort, a cycle and duplicate definitions, an IR-3 initializer input, a data-dependent
reshape, a node without a rule, every rule's refusal, the external-data location / offset / length cases, junk files
and a missing file. The Python boundary (UnsupportedModel and `.problems`, supported_ops) is an adapter's: python_capi.

PARALLEL PLAN: the cases are independent; they run across the host cores (`check_cases`). The reader's handle table
is unlocked (autograd/import_reader.mojo `_ONNX_GRAPHS`), so every model is read on this thread first, the cases only
look their own handle up, and every handle is closed on this thread after them (as checks/native_tests/
core_import_lower.mojo does).
"""
from std.memory import bitcast
from std.testing import TestSuite

from autograd.import_reader import (
    AK_FLOAT, AK_FLOATS, AK_INT, AK_INTS, AK_STRING, AK_STRINGS, AK_TENSOR, GValue, OnnxPtr, TRec, dtype_name,
    onnx_buffers, onnx_close, onnx_graph, onnx_read, onnx_read_lent,
)
from core.onnx_proto import pb_view
from autograd.import_refusal import onnx_reader_refusal
from autograd.import_resolve import onnx_resolve
from core.refusal_fields import refusal_field_value, refusal_message
from checks.native_tests.testsuite_cases import check_cases, fixture_path, require

comptime _FAMILY = "onnx_reader"
comptime _FNV_OFFSET: UInt64 = 14695981039346656037
comptime _FNV_PRIME: UInt64 = 1099511628211


# ------------------------------------------------------------------------------------------------ files

def _text(path: String) raises -> String:
    var f = open(path, "r")
    var text = f.read()
    f.close()
    return text^


def _tokens(line: String) -> List[String]:
    var out = List[String]()
    for t in line.split(" "):  # small-loop(one line's tokens)
        var s = String(t)
        if s.byte_length() > 0:
            out.append(s^)
    return out^


def _lines(text: String) -> List[String]:
    var out = List[String]()
    for raw in text.splitlines():  # small-loop(a fixture's lines)
        out.append(String(raw))
    return out^


# ------------------------------------------------------------------------------------------------ the digest

def _name(s: String) -> String:
    return "=" + s


def _dims(d: List[Int]) -> String:
    var s = String("[")
    for i in range(len(d)):  # small-loop(one shape's axes)
        if i > 0:
            s += ","
        s += String(d[i])
    return s + "]"


def _value_dims(g: OnnxPtr, v: GValue) -> String:
    var s = String("[")
    for i in range(len(v.dims)):  # small-loop(one value's axes)
        if i > 0:
            s += ","
        if v.dim_str[i] >= 0:
            s += "s:" + g[].st.text(v.dim_str[i])
        else:
            s += String(v.dims[i])
    return s + "]"


def _fbits(v: Float64) -> String:
    return String(bitcast[DType.uint64](v))


def _fnv(address: Int, count: Int) -> UInt64:
    var h = _FNV_OFFSET
    if count == 0 or address == 0:
        return h
    var p = UnsafePointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(count):  # small-loop(one tensor's bytes, a few kilobytes)
        h = (h ^ UInt64(p[i])) * _FNV_PRIME
    return h


def _tensor(g: OnnxPtr, buffers: List[Int], t: TRec) raises -> String:
    var address = 0
    if t.nbytes > 0:
        require(t.buf >= 0 and t.buf < len(buffers), "tensor " + g[].st.text(t.name) + ": buffer " + String(t.buf))
        address = buffers[t.buf] + t.off
    return (_name(g[].st.text(t.name)) + " " + dtype_name(t.dtype) + " " + _dims(t.dims) + " " + String(t.nbytes)
            + " " + String(_fnv(address, t.nbytes)))


def _read_digest(h: Int) raises -> String:
    """The graph of handle `h` in the generator's words."""
    var g = onnx_graph(h)
    var buffers = onnx_buffers(h)
    var out = "opset " + String(g[].opset) + "\n"
    for i in range(len(g[].inputs)):  # small-loop(graph inputs)
        ref v = g[].inputs[i]
        out += "input " + _name(g[].st.text(v.name)) + " " + dtype_name(v.dtype) + " " + _value_dims(g, v) + "\n"
    for i in range(len(g[].outputs)):  # small-loop(graph outputs)
        ref v = g[].outputs[i]
        out += "output " + _name(g[].st.text(v.name)) + " " + dtype_name(v.dtype) + " " + _value_dims(g, v) + "\n"
    for i in range(len(g[].nodes)):  # small-loop(graph nodes)
        ref n = g[].nodes[i]
        out += ("node " + _name(g[].st.text(n.op)) + " " + _name(g[].st.text(n.domain)) + " "
                + _name(g[].st.text(n.name)) + " in " + String(len(n.inputs)))
        for k in range(len(n.inputs)):  # small-loop(node inputs)
            out += " " + _name(g[].st.text(n.inputs[k]))
        out += " out " + String(len(n.outputs))
        for k in range(len(n.outputs)):  # small-loop(node outputs)
            out += " " + _name(g[].st.text(n.outputs[k]))
        out += "\n"
        # Python's dict order: a name at its first position, with its last value
        for k in range(len(n.attrs)):  # small-loop(node attributes)
            var seen = False
            for j in range(k):  # small-loop(node attributes)
                if n.attrs[j].name == n.attrs[k].name:
                    seen = True
            if seen:
                continue
            var last = k
            for j in range(k + 1, len(n.attrs)):  # small-loop(node attributes)
                if n.attrs[j].name == n.attrs[k].name:
                    last = j
            ref a = n.attrs[last]
            out += "attr " + _name(g[].st.text(a.name)) + " "
            if a.kind == AK_FLOAT:
                out += "f " + _fbits(a.f)
            elif a.kind == AK_INT:
                out += "i " + String(a.i)
            elif a.kind == AK_STRING:
                out += "s " + _name(g[].st.text(a.s))
            elif a.kind == AK_TENSOR:
                out += "t " + _tensor(g, buffers, a.tensors[0])
            elif a.kind == AK_FLOATS:
                if len(a.floats) == 0:
                    out += "l0"
                else:
                    out += "fs " + String(len(a.floats))
                    for j in range(len(a.floats)):  # small-loop(attribute list)
                        out += " " + _fbits(a.floats[j])
            elif a.kind == AK_INTS:
                if len(a.ints) == 0:
                    out += "l0"
                else:
                    out += "is " + String(len(a.ints))
                    for j in range(len(a.ints)):  # small-loop(attribute list)
                        out += " " + String(a.ints[j])
            elif a.kind == AK_STRINGS:
                if len(a.strs) == 0:
                    out += "l0"
                else:
                    out += "ss " + String(len(a.strs))
                    for j in range(len(a.strs)):  # small-loop(attribute list)
                        out += " " + _name(g[].st.text(a.strs[j]))
            else:
                if len(a.tensors) == 0:
                    out += "l0"
                else:
                    out += "ts " + String(len(a.tensors))
                    for j in range(len(a.tensors)):  # small-loop(attribute list)
                        out += " " + _tensor(g, buffers, a.tensors[j])
            out += "\n"
    for i in range(len(g[].inits)):  # small-loop(initializers)
        out += "init " + _tensor(g, buffers, g[].inits[i]) + "\n"
    return out^


def _sorted(var lines: List[String]) -> List[String]:
    """Insertion sort by bytes (Python's sorted() of ASCII lines)."""
    for i in range(1, len(lines)):  # small-loop(a few folded values)
        var j = i
        while j > 0 and lines[j] < lines[j - 1]:
            var t = lines[j].copy()
            lines[j] = lines[j - 1].copy()
            lines[j - 1] = t^
            j -= 1
    return lines^


def _resolve_digest(h: Int, shapes_path: String) raises -> String:
    """`onnx_resolve` of handle `h` on the stored shapes argument, in the generator's words."""
    var names = List[String]()
    var flat = List[Int]()
    var shape_lines = _lines(_text(shapes_path))
    for line in shape_lines:  # small-loop(the shapes argument)
        var t = _tokens(line)
        if len(t) == 0:
            continue
        names.append(t[0].copy())
        for k in range(1, len(t)):  # small-loop(rank and dims)
            flat.append(Int(t[k]))
    var r = onnx_resolve(h, names, flat)
    require(len(r.words) > 2, shapes_path + ": a resolution without its header")
    if r.words[2] != 0:
        return "fatal " + r.strs[r.words[3]] + "\n"
    var w = r.words.copy()
    var at = 3
    var out = String("")
    var n = w[at]
    at += 1
    for _ in range(n):  # small-loop(resolved values)
        var nm = w[at]
        var dt = w[at + 1]
        var rank = w[at + 2]
        at += 3
        var d = List[Int]()
        for _ in range(rank):  # small-loop(one shape's axes)
            d.append(w[at])
            at += 1
        out += "shape " + _name(r.strs[nm]) + " " + dtype_name(dt) + " " + _dims(d) + "\n"
    var folds = List[String]()
    n = w[at]
    at += 1
    for _ in range(n):  # small-loop(folded values)
        var nm = w[at]
        var count = w[at + 1]
        at += 2
        var v = List[Int]()
        for _ in range(count):  # small-loop(one value's integers)
            v.append(w[at])
            at += 1
        folds.append("fold " + _name(r.strs[nm]) + " " + _dims(v))
    var sorted_folds = _sorted(folds^)
    for line in sorted_folds:  # small-loop(folded values)
        out += line + "\n"
    n = w[at]
    at += 1
    for _ in range(n):  # small-loop(nodes without a rule)
        out += "norule " + _name(r.strs[w[at]]) + "\n"
        at += 1
    n = w[at]
    at += 1
    for _ in range(n):  # small-loop(problems)
        var op = w[at + 1]
        out += ("problem " + _name(r.strs[w[at]]) + " " + (String("-") if op < 0 else _name(r.strs[op])) + " "
                + r.strs[w[at + 2]] + "\n")
        at += 3
    return out^


def _same(got: String, want: String, what: String) raises:
    """Text for text; the first differing line in the message."""
    if got == want:
        return
    var a = _lines(got)
    var b = _lines(want)
    var k = 0
    while k < len(a) and k < len(b) and a[k] == b[k]:
        k += 1
    var mine = a[k].copy() if k < len(a) else String("<end>")
    var theirs = b[k].copy() if k < len(b) else String("<end>")
    raise Error(what + ": line " + String(k + 1) + " is\n        " + mine + "\n      the old reader's is\n        "
                + theirs)


# ------------------------------------------------------------------------------------------------ the cases

def _case(cid: String, rel: String, resolutions: Int, h: Int) raises:
    var expect = String("expect/") + cid
    var path = fixture_path(_FAMILY, rel)
    var refused = False
    var text = String("")
    try:
        onnx_reader_refusal(h, path)
    except e:
        refused = True
        text = String(e)
    if refused:
        # the message is the old reader's words; a problems refusal also carries the old UnsupportedModel's
        # `.source` as its field line (core/refusal_fields.mojo; lane gaps-core)
        if text.find("cannot be imported:") >= 0:
            require(refusal_field_value(text, "source") == path, cid + ": the refusal's source field is not the path")
        _same("refusal\n" + refusal_message(text) + "\n", _text(fixture_path(_FAMILY, expect + ".read")), cid + " read")
        require(resolutions == 0, cid + ": refused, yet cases.txt names resolutions")
        return
    _same(_read_digest(h), _text(fixture_path(_FAMILY, expect + ".read")), cid + " read")
    if len(onnx_graph(h)[].buf_kind) == 2:
        # the same model given as bytes this check holds, with no path: the same graph (a model with an external data
        # file has a third buffer: given as bytes it is refused, the verify test identity.w965.import-model-bytes-refused)
        var body = List[UInt8]()
        with open(path, "r") as fh:
            body = fh.read_bytes()
        var lent = onnx_read_lent(pb_view(Int(body.unsafe_ptr()), len(body)), String(""))
        try:
            _same(_read_digest(lent), _text(fixture_path(_FAMILY, expect + ".read")), cid + " read from bytes")
        finally:
            onnx_close(lent)
        _ = len(body)  # lent to the graph until it is closed
    for k in range(resolutions):  # small-loop(the case's shapes arguments)
        var stem = expect + ".r" + String(k)
        _same(_resolve_digest(h, fixture_path(_FAMILY, stem + ".shapes")), _text(fixture_path(_FAMILY, stem)),
              cid + " resolution " + String(k))


def test_onnx_reader_against_the_old_reader() raises:
    var ids = List[String]()
    var rels = List[String]()
    var counts = List[Int]()
    var case_lines = _lines(_text(fixture_path(_FAMILY, "cases.txt")))
    for line in case_lines:  # driver-loop: over the case table
        var t = _tokens(line)
        if len(t) == 0:
            continue
        require(len(t) == 3, "cases.txt: a line is `<id> <model> <resolutions>`: " + line)
        ids.append(t[0].copy())
        rels.append(t[1].copy())
        counts.append(Int(t[2]))
    require(len(ids) >= 30, "cases.txt names " + String(len(ids)) + " cases; the generator writes every old case")
    var handles = List[Int]()
    for i in range(len(ids)):  # driver-loop: over the cases, read on this thread (the unlocked handle table)
        handles.append(onnx_read(fixture_path(_FAMILY, rels[i])))
    def body(i: Int) raises {imm ids, imm rels, imm counts, imm handles}:
        _case(ids[i], rels[i], counts[i], handles[i])
    try:
        check_cases("onnx_reader", len(ids), body)
    finally:
        for i in range(len(handles)):  # driver-loop: over the cases, closed on this thread
            onnx_close(handles[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
