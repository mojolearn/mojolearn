#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The stored fixtures of the ONNX reader's native check (checks/native_tests/onnx_reader.mojo; lane parity-tests,
2026-12-09).

    python3 -I tools/oracle/gen_onnx_reader.py [--write] [--jobs N]

WHAT IT REPLACES. The old package's tests of the ONNX reader (bindings/mojolearn/tests/test_import_onnx.py and
test_import_onnx_native.py, last at e8b04101e1^) compared the Mojo reader (autograd/import_reader.mojo) and its shape
resolution (autograd/import_resolve.mojo), through the old package's internals, with the Python reader they replaced,
field for field, on every model file the tests wrote with their own protobuf writer. The reader is core now and the old
package is gone, so the comparison is a Mojo native check over stored fixtures (AGENTS.md "Testing is in Mojo"):
this tool runs the old Python reader and resolution, kept as oracles beside it (onnx_reader_oracle.py,
onnx_resolve_oracle.py, onnx_proto_oracle.py over the records of onnx_ir.py), ONCE, offline, and pins what they say;
the Mojo check reads the same model files through the core and compares. No `onnx`, `torch` or NumPy: the models are
written by onnx_fixture.py (the old tests' writer, unchanged). Nothing here is imported by a test or by the product.

WHAT IT WRITES, under src/checks/native_tests/fixtures/onnx_reader/ (one fixture pack case: tools/fixture_packs.py
tracks it as onnx_reader.tar):
  graphs/, refuse/, external/   the model files (and their external data files) of every case, as the old tests wrote
                                them (the eight shared fixtures, every refusal, external-data and junk-file case)
  cases.txt                     one line per case: `<id> <model path under onnx_reader/> <resolutions>`
  expect/<id>.read              the oracle reader's answer, as the DIGEST below
  expect/<id>.r<k>.shapes       the shapes argument of resolution k: one `<input> <rank> <dims...>` line per entry, in
                                order; empty: no shapes (None)
  expect/<id>.r<k>              the oracle resolution's answer on the oracle's graph, as the DIGEST below

THE DIGEST (the Mojo check renders the core's answer in the same words; the two must change together). Tokens are
separated by single spaces; a name token is `=` then the name (so an absent optional input reads `=`); dims are
`[d,d,...]` with a symbolic axis as `s:<name>`; a float is the decimal of its float64 bits; tensor bytes are their
count and FNV-1a 64 (decimal).
  read, model read:  `opset <n>`, then `input =<name> <dtype> <dims>` and `output ...` per graph value, then per node
                     in order `node =<op> =<domain> =<name> in <k> =<x>... out <m> =<y>...` followed by its attributes
                     in dict order (first position, last value) `attr =<name> <kind> <payload>` (kinds: f <bits>,
                     i <int>, s =<text>, t <tensor>, fs <n> <bits>..., is <n> <int>..., ss <n> =<text>...,
                     ts <n> <tensor>..., l0 for an empty list), then `init <tensor>` per initializer in order; a tensor
                     is `=<name> <dtype> <dims> <nbytes> <fnv>`.
  read, refused:     `refusal` then the whole refusal text as the core raises it (the class word first, "ValueError:
                     ...", the old importers.UnsupportedModel's words for listed problems, onnx_ir.py).
  resolution:        `shape =<name> <dtype> <dims>` per value in dict order, `fold =<name> [<ints>]` per folded value
                     sorted by name (the old test compared the folded dict, not its order), `norule =<name>` per node
                     without a shape rule, `problem =<name> =<op>|- <reason>` per problem.

THE OLD FACTS. Before an answer is pinned, the assertions of test_import_onnx.py that checked the graph against what
the fixtures DECLARE (ops, inputs, outputs, initializer bytes, output shapes at batch 1 and 7, attributes, the attention
intermediates, the folded shape target, the refusal words and problems, the sort order, the rule outcomes) are asserted
on the oracle (`_case_facts`; run it without -O). A failing fact stops the generator: the pinned text the core is
compared with is then the declared graph, not only the old reader's opinion of it (audit parity-tests, 2026-12-09).

Without --write it builds everything in a scratch tree laid out like the repository (the messages carry the model's
relative path, so the oracle runs from that tree's root) and reports every file that differs from the repository's
(exit 1 when any does); with --write it writes the repository's. PARALLEL PLAN: the cases are independent units; their
oracle runs go across every core (ProcessPoolExecutor, --jobs, default os.cpu_count()); the model writing is a few
kilobytes, serial by nature (shared directories) and done first.
"""
from __future__ import annotations

import argparse
import filecmp
import os
import pathlib
import shutil
import struct
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import onnx_fixture as fx  # noqa: E402
import onnx_reader_oracle as oracle  # noqa: E402
import onnx_resolve_oracle as resolve_oracle  # noqa: E402
from onnx_ir import TensorInfo, UnsupportedModel  # noqa: E402

#: the case directory, relative to the repository root (where the native checks run): FIXTURE_ROOT/onnx_reader
REL = "src/checks/native_tests/fixtures/onnx_reader"

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1


# ------------------------------------------------------------------------------------------------ the digest

def fnv(data):
    h = FNV_OFFSET
    for b in bytes(data):  # a few kilobytes per tensor
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def name(n):
    return "=" + n


def dims(shape):
    return "[" + ",".join(("s:" + d) if isinstance(d, str) else str(int(d)) for d in shape) + "]"


def fbits(v):
    return str(struct.unpack("<Q", struct.pack("<d", float(v)))[0])


def tensor(t):
    data = bytes(t.data) if t.data is not None else b""
    return f"{name(t.name)} {t.dtype} {dims(t.shape)} {len(data)} {fnv(data)}"


def attr_payload(v):
    if isinstance(v, TensorInfo):
        return "t " + tensor(v)
    if isinstance(v, bool) or isinstance(v, int):
        return f"i {int(v)}"
    if isinstance(v, float):
        return "f " + fbits(v)
    if isinstance(v, str):
        return "s " + name(v)
    v = tuple(v)
    if not v:
        return "l0"
    if all(isinstance(x, TensorInfo) for x in v):
        return f"ts {len(v)} " + " ".join(tensor(x) for x in v)
    if all(isinstance(x, str) for x in v):
        return f"ss {len(v)} " + " ".join(name(x) for x in v)
    if all(isinstance(x, float) for x in v):
        return f"fs {len(v)} " + " ".join(fbits(x) for x in v)
    return f"is {len(v)} " + " ".join(str(int(x)) for x in v)


def read_digest(g):
    lines = [f"opset {g.opset}"]
    for kind, values in (("input", g.inputs), ("output", g.outputs)):
        for nm, dt, shape in values:
            lines.append(f"{kind} {name(nm)} {dt} {dims(shape)}")
    for n in g.nodes:
        ins = " ".join(name(x) for x in n.inputs)
        outs = " ".join(name(y) for y in n.outputs)
        lines.append(f"node {name(n.op)} {name(n.domain)} {name(n.name)} in {len(n.inputs)}"
                     + (" " + ins if ins else "") + f" out {len(n.outputs)}" + (" " + outs if outs else ""))
        for k, v in n.attrs.items():
            lines.append(f"attr {name(k)} {attr_payload(v)}")
    for t in g.initializers.values():
        lines.append("init " + tensor(t))
    return "\n".join(lines) + "\n"


def refusal_text(e):
    """The refusal as the core raises it: its class word, then the message (an UnsupportedModel keeps its own class
    word since lane core12: src/autograd/import_refusal.mojo)."""
    word = "UnsupportedModel" if isinstance(e, UnsupportedModel) else type(e).__name__
    return f"{word}: {e}"


def resolve_digest(r):
    lines = [f"shape {name(k)} {r.dtypes[k]} {dims(v)}" for k, v in r.shapes.items()]
    lines += sorted(f"fold {name(k)} {dims(v)}" for k, v in r.folded.items())
    lines += [f"norule {name(k)}" for k in r.no_rule]
    lines += [f"problem {name(p[0])} {'-' if p[1] is None else name(p[1])} {p[2]}" for p in r.problems]
    return "\n".join(lines) + ("\n" if lines else "")


def shapes_text(shapes):
    if shapes is None:
        return ""
    return "".join(f"{k} {len(v)}" + "".join(f" {int(d)}" for d in v) + "\n" for k, v in shapes.items())


# ------------------------------------------------------------------------------------------------ the models

def _ext_body(nm, loc, nbytes, offset=None):
    """A float32 (2, 2) TensorProto body whose data sits in external file ``loc`` (test_import_onnx_native.py)."""
    body = (fx.f_packed_ints(1, (2, 2)) + fx.f_int(2, 1) + fx.f_str(8, nm)
            + fx.f_bytes(13, fx.f_str(1, "location") + fx.f_str(2, loc)))
    if offset is not None:
        body += fx.f_bytes(13, fx.f_str(1, "offset") + fx.f_str(2, offset))
    if nbytes is not None:
        body += fx.f_bytes(13, fx.f_str(1, "length") + fx.f_str(2, str(nbytes)))
    return body + fx.f_int(14, 1)


def _graph_file(directory, fname, init_bodies, nodes=None, inputs=None, outputs=None):
    """A model of MatMul(x, w) whose initializers are the given TensorProto bodies (test_import_onnx_native.py)."""
    nodes = nodes if nodes is not None else [fx.node("MatMul", ["x", "w"], ["y"], name="mm")]
    inputs = inputs if inputs is not None else [("x", "f32", (2, 2))]
    outputs = outputs if outputs is not None else [("y", "f32", (2, 2))]
    g = b"".join(fx.f_bytes(1, fx.node_proto(n)) for n in nodes) + fx.f_str(2, "fixture")
    g += b"".join(fx.f_bytes(5, b) for b in init_bodies)
    g += b"".join(fx.f_bytes(11, fx.value_info(*v)) for v in inputs)
    g += b"".join(fx.f_bytes(12, fx.value_info(*v)) for v in outputs)
    m = fx.f_int(1, 8) + fx.f_bytes(8, fx.f_str(1, "") + fx.f_int(2, 17)) + fx.f_bytes(7, g)
    path = os.path.join(directory, fname)
    with open(path, "wb") as fh:
        fh.write(m)
    return path


def _typed_model(directory):
    """test_import_onnx_native.py test_typed_fields_and_constants: typed fields, every Constant form, a few rules."""
    inits = [fx.tensor("wf", "f32", (2, 2), (1.0, -2.0, 3.5, 0.25), typed=True),
             fx.tensor("ids", "i64", (3,), (0, -1, 1), typed=True)]
    i32 = (fx.f_packed_ints(1, (2,)) + fx.f_int(2, 6) + fx.f_str(8, "i32w") + fx.f_packed_ints(5, (7, -9)))
    f16 = (fx.f_packed_ints(1, (2,)) + fx.f_int(2, 10) + fx.f_str(8, "h16") + fx.f_packed_ints(5, (0x3C00, 0xBC00)))
    bools = (fx.f_packed_ints(1, (3,)) + fx.f_int(2, 9) + fx.f_str(8, "flags") + fx.f_packed_ints(5, (1, 0, 1)))
    empty = fx.f_packed_ints(1, (0, 3)) + fx.f_int(2, 1) + fx.f_str(8, "nothing")
    nodes = [fx.node("Constant", [], ["cf"], name="c_float", value_float=0.5),
             fx.node("Constant", [], ["cfs"], name="c_floats", value_floats=(1.5, 2.5)),
             fx.node("Constant", [], ["ci"], name="c_int", value_int=-3),
             fx.node("Constant", [], ["ct"], name="c_tensor", value=fx.tensor("v", "i64", (2,), (4, 5))),
             fx.node("MatMul", ["x", "wf"], ["m"], name="mm"),
             fx.node("Mul", ["m", "cf"], ["y"], name="mul"),
             fx.node("ConstantOfShape", ["ct"], ["z"], name="cos", value=fx.tensor("fill", "i64", (1,), (2,))),
             fx.node("Shape", ["z"], ["zs"], name="zshape"),
             fx.node("Range", ["ci", "ct", "ci"], ["rg"], name="range"),
             fx.node("Cast", ["ids"], ["idb"], name="tobool", to=9),
             fx.node("Softmax", ["y"], ["p"], name="sm", axis=-1),
             fx.node("Pad", ["x", "padv"], ["xp"], name="pad", mode="constant"),
             fx.node("Gemm", ["x", "wf"], ["gy"], name="g", transA=1, alpha=1.0)]
    padv = fx.tensor("padv", "i64", (4,), (0, 1, 0, 1))
    bodies = [fx.tensor_proto(t) for t in inits + [padv]] + [i32, f16, bools, empty]
    return _graph_file(directory, "typed.onnx", bodies, nodes=nodes, inputs=[("x", "f32", (2, 2))],
                       outputs=[("p", "f32", (2, 2)), ("z", "i64", (4, 5)), ("rg", "i64", ("r",)),
                                ("idb", "bool", (3,)), ("xp", "f32", (2, 4)), ("gy", "f32", (2, 2)),
                                ("zs", "i64", (2,))])


def _refused_model(directory):
    """test_import_onnx_native.py test_resolve_refusals: one model whose nodes each meet a refusal of a rule."""
    inits = [fx.weight("w", (4, 2, 3, 3), 51), fx.tensor("scales", "f32", (4,), (1.0, 1.0, 2.0, 2.0)),
             fx.weight("table", (10, 3), 52)]
    nodes = [fx.node("Conv", ["x", "w"], ["c"], name="conv_g2", kernel_shape=(3, 3), group=2),
             fx.node("Resize", ["c", "", "scales"], ["r"], name="up", mode="nearest"),
             fx.node("Floor", ["y"], ["yf"], name="floor"),
             fx.node("Cast", ["yf"], ["target"], name="cast", to=7),
             fx.node("Reshape", ["x2", "target"], ["xr"], name="reshape_dd"),
             fx.node("Gather", ["table", "ids"], ["e"], name="emb", axis=0),
             fx.node("MatMul", ["x2", "x2"], ["bad"], name="inner"),
             fx.node("Transpose", ["x2"], ["xt"], name="tp", perm=(0, 0)),
             fx.node("Squeeze", ["x2", "ax0"], ["sq"], name="sq"),
             fx.node("Split", ["x2"], ["s1", "s2", "s3", "s4"], name="split", axis=1),
             fx.node("Concat", ["x2", "y"], ["cc"], name="cat", axis=0),
             fx.node("Gather", ["x2", "big"], ["gb"], name="oob", axis=1)]
    return fx.make_model(os.path.join(directory, "refused.onnx"), nodes,
                         [("x", "f32", (2, 4, 6, 6)), ("y", "f32", (2,)), ("x2", "f32", (2, 6)), ("ids", "i64", (5,))],
                         [("r", "f32", (2, 4, 8, 8)), ("xr", "f32", (3, 4)), ("e", "f32", (5, 3)),
                          ("xt", "f32", (6, 2))],
                         inits + [fx.tensor("ax0", "i64", (1,), (0,)), fx.tensor("big", "i64", (2,), (7, -9))])


def build(base):
    """Write every model under `base` (the onnx_reader case directory); return [(id, path under base, [shapes or
    None, ...])] in a fixed order. The cases of the two old test files, each once."""
    cases = []
    graphs, refuse, external = (os.path.join(base, d) for d in ("graphs", "refuse", "external"))
    for d in (graphs, refuse, external, os.path.join(external, "sub")):
        os.makedirs(d, exist_ok=True)

    def rel(path):
        return os.path.relpath(path, base).replace(os.sep, "/")

    # the shared fixtures (test_fixture_graph_and_resolve_match; test_import_onnx.py's round trip, attention shapes,
    # shape folding): the open batch axis, two batch sizes, an unknown input beside, an empty, a wrong-rank and a
    # wrong-size shape
    for fixture in sorted(fx.FIXTURES):
        f = fx.write_fixture(fixture, graphs)
        iname, _, ishape = f.inputs[0]
        rest = tuple(ishape[1:])
        # (audit parity-tests: the last, a fixed axis of the wrong size, test_import_onnx.py
        # test_refuse_unresolved_axis_by_input_name's "does not match", which the cases above did not carry)
        cases.append((fixture, rel(f.path),
                      [None, {iname: (1,) + rest}, {iname: (7,) + rest}, {iname: (3,) + rest, "not_an_input": (1,)},
                       {iname: (0,) + rest}, {iname: (2,)}, {iname: (3,) + rest[:-1] + (rest[-1] + 1,)}]))
    # the refusals by version, domain and dtype, and every problem in one error
    cases.append(("opset12", rel(fx.make_model(os.path.join(refuse, "old.onnx"), [fx.node("Relu", ["x"], ["y"], name="r")],
                                               [("x", "f32", (2, 2))], [("y", "f32", (2, 2))], opset=12)), []))
    nodes = [fx.node("Relu", ["x"], ["h"], name="r"),
             fx.node("LinearClassifier", ["h"], ["y"], name="clf", domain="ai.onnx.ml", coefficients=(1.0, 2.0))]
    cases.append(("ml_domain", rel(fx.make_model(os.path.join(refuse, "ml.onnx"), nodes, [("x", "f32", (2, 1))],
                                                 [("y", "f32", (2, 1))], extra_opsets=[("ai.onnx.ml", 3)])), []))
    t = fx.tensor("w8", "f8e4m3fn", (2, 2), raw=bytes(4))
    cases.append(("float8", rel(fx.make_model(os.path.join(refuse, "f8.onnx"),
                                              [fx.node("MatMul", ["x", "w8"], ["y"], name="mm")],
                                              [("x", "f32", (2, 2))], [("y", "f32", (2, 2))], [t])), []))
    nodes = [fx.node("MatMul", ["x", "w8"], ["h"], name="mm"),
             fx.node("TreeEnsembleRegressor", ["h"], ["y"], name="trees", domain="ai.onnx.ml")]
    cases.append(("many", rel(fx.make_model(os.path.join(refuse, "many.onnx"), nodes, [("x", "f32", (2, 2))],
                                            [("y", "f32", (2, 1))], [fx.tensor("w8", "u8", (2, 2), raw=bytes(4))],
                                            opset=11, extra_opsets=[("ai.onnx.ml", 3)])), []))
    # typed fields and constants; the graph order and definition problems
    cases.append(("typed", rel(_typed_model(refuse)), [None]))
    nodes = [fx.node("Relu", ["h"], ["y"], name="second"), fx.node("Sigmoid", ["x"], ["h"], name="first")]
    cases.append(("unsorted", rel(fx.make_model(os.path.join(refuse, "unsorted.onnx"), nodes, [("x", "f32", (2, 3))],
                                                [("y", "f32", (2, 3))])), [None]))
    cyc = [fx.node("Relu", ["b"], ["a"], name="ra"), fx.node("Relu", ["a"], ["b"], name="rb"),
           fx.node("Relu", ["x"], ["y"], name="ok")]
    cases.append(("cycle", rel(fx.make_model(os.path.join(refuse, "cycle.onnx"), cyc, [("x", "f32", (2,))],
                                             [("y", "f32", (2,))])), []))
    dup = [fx.node("Relu", ["x"], ["y"], name="one"), fx.node("Sigmoid", ["x"], ["y"], name="two"),
           fx.node("Relu", ["nope"], ["z"])]
    cases.append(("dup", rel(fx.make_model(os.path.join(refuse, "dup.onnx"), dup, [("x", "f32", (2,))],
                                           [("y", "f32", (2,)), ("w", "f32", (2,))])), []))
    ir3 = [fx.node("MatMul", ["x", "w"], ["y"], name="mm")]
    cases.append(("ir3", rel(fx.make_model(os.path.join(refuse, "ir3.onnx"), ir3,
                                           [("x", "f32", ("n", 2)), ("w", "f32", (2, 2))], [("y", "f32", ("n", 2))],
                                           [fx.weight("w", (2, 2), 3)])), []))
    # the resolution's refusals: a data-dependent reshape, a node without a rule, every rule's refusal at once
    nodes = [fx.node("Reshape", ["x", "shp"], ["y"], name="dyn_reshape")]
    cases.append(("dyn_reshape", rel(fx.make_model(os.path.join(refuse, "dyn.onnx"), nodes,
                                                   [("x", "f32", (2, 3)), ("shp", "i64", (2,))],
                                                   [("y", "f32", (3, 2))])), [None]))
    nodes = [fx.node("Resize", ["x"], ["y"], name="up"), fx.node("Relu", ["y"], ["z"], name="after")]
    cases.append(("resize", rel(fx.make_model(os.path.join(refuse, "resize.onnx"), nodes,
                                              [("x", "f32", (1, 1, 2, 2))], [("z", "f32", (1, 1, 4, 4))])), [None]))
    nodes = [fx.node("Det", ["x"], ["y"], name="up"), fx.node("Relu", ["y"], ["z"], name="after")]
    cases.append(("no_rule", rel(fx.make_model(os.path.join(refuse, "det.onnx"), nodes, [("x", "f32", (1, 1, 2, 2))],
                                               [("z", "f32", (1, 1, 4, 4))])), [None]))
    cases.append(("refused", rel(_refused_model(refuse)), [None, {"x": (2, 4, 6, 6), "ids": (5,)}]))
    # files that are not ONNX models, and a missing one (never written)
    for k, body in enumerate((b"\xff\xff\xff", b"\x08", b"\x3a\x05ab", b"\x0f", b"")):
        path = os.path.join(refuse, f"junk{k}.onnx")
        with open(path, "wb") as fh:
            fh.write(body)
        cases.append((f"junk{k}", rel(path), []))
    cases.append(("missing_file", "refuse/does_not_exist.onnx", []))
    # external data: the sharded fixture is above; a location outside the model's directory, and the location,
    # offset and length cases (test_external_data_cases)
    t = fx.weight("w", (2, 2), 1, external="../escape.bin")
    cases.append(("ext_escape", rel(fx.make_model(os.path.join(external, "sub", "m.onnx"),
                                                  [fx.node("MatMul", ["x", "w"], ["y"], name="mm")],
                                                  [("x", "f32", (2, 2))], [("y", "f32", (2, 2))], [t])), []))
    with open(os.path.join(external, "short.bin"), "wb") as fh:
        fh.write(fx.weight("w", (2, 2), 1).data)
    for fname, body in (("abs.onnx", _ext_body("w", "/abs/w.bin", 16)),
                        ("missing.onnx", _ext_body("w", "missing.bin", 16)),
                        ("noloc.onnx", _ext_body("w", "", 16)),
                        ("offset_ok.onnx", _ext_body("w", "short.bin", 16, offset=" 0_0 ")),
                        ("badlen.onnx", _ext_body("w", "short.bin", 16, offset="1")),
                        ("badoff.onnx", _ext_body("w", "short.bin", None, offset="x1")),
                        ("wronglen.onnx", _ext_body("w", "short.bin", 12))):
        cases.append(("ext_" + fname[:-5], rel(_graph_file(external, fname, [body])), []))
    return cases


# ------------------------------------------------------------------------------------------------ the old facts

def _fixture_facts(cid, g, resolved):
    """test_import_onnx.py's checks of a shared fixture against what the fixture DECLARES (not against a reader):
    the ops, inputs, outputs and initializer bytes, and every output shape at batch 1 and 7 with no problem. Asserted
    on the oracle before its answer is pinned, so the pinned text the core is compared with is the declared graph."""
    with tempfile.TemporaryDirectory() as d:
        f = fx.write_fixture(cid, d)
        assert [n.op for n in g.nodes] == [op for op in f.ops if op != "Constant"], cid
        assert all(n.domain == "" and n.name for n in g.nodes), cid
        assert g.inputs == tuple((nm, dt, tuple(shp)) for nm, dt, shp in f.inputs), cid
        assert g.outputs == tuple((nm, dt, tuple(shp)) for nm, dt, shp in f.outputs), cid
        for nm, t in f.initializers.items():
            got = g.initializers[nm]
            assert (got.dtype, tuple(got.shape)) == (t.dtype, tuple(t.shape)) and bytes(got.data) == t.data, (cid, nm)
        for k, b in ((1, 1), (2, 7)):  # resolutions 1 and 2 are batch 1 and 7 (build)
            assert not resolved[k].problems, (cid, b, resolved[k].problems)
            for out, shp in f.output_shape(b).items():
                assert resolved[k].shapes[out] == shp, (cid, b, out, resolved[k].shapes[out], shp)
        assert resolved[6].problems and any("does not match" in p[2] for p in resolved[6].problems), cid
        if cid == "external_sharded":
            assert os.path.getsize(os.path.join(d, "shard0.bin")) == 4 * (30 + 5)
            assert os.path.getsize(os.path.join(d, "shard1.bin")) == 4 * (5 + 5 + 15 + 3)
    if cid == "conv_relu_maxpool_flatten_gemm":
        conv, _, pool, flat, gemm = g.nodes
        assert conv.attrs == {"kernel_shape": (3, 3), "pads": (1, 1, 1, 1), "strides": (1, 1)}
        assert pool.attrs["kernel_shape"] == (2, 2) and flat.attrs == {"axis": 1}
        assert gemm.attrs == {"transB": 1} and gemm.inputs == ("f", "fc_w", "fc_b")
    if cid == "linear_layernorm_linear":
        ln = g.nodes[1]
        assert ln.attrs["axis"] == -1 and abs(ln.attrs["epsilon"] - 1e-5) < 1e-12
        assert resolved[0].problems[0][0] == "x" and "open" in resolved[0].problems[0][2]
        assert resolved[3].problems[0][0] == "not_an_input"  # the old test's unknown input "z"
    if cid == "attention_two_head_causal":
        s = resolve_oracle.resolve(g, {"x": (3, 5, 8)}).shapes
        assert s["qh"] == (3, 5, 2, 4) and s["qt"] == (3, 2, 5, 4) and s["kt"] == (3, 2, 4, 5)
        assert s["s"] == (3, 2, 5, 5) and s["sm"] == (3, 2, 5, 5) and s["o"] == (3, 2, 5, 4)
        assert s["om"] == (3, 5, 8) and s["y"] == (3, 5, 8)
    if cid == "shape_fold":
        assert resolve_oracle.int_values(g.initializers["axes0"]) == (0,)
        assert resolve_oracle.int_values(g.initializers["minus_one"]) == (-1,)
        r = resolve_oracle.resolve(g, {"x": (4, 2, 3)})
        assert not r.problems and not r.no_rule
        assert r.folded["s"] == (4, 2, 3) and r.folded["b"] == (4,) and r.folded["target"] == (4, -1)
        assert r.shapes["r"] == (4, 6) and r.dtypes["s"] == "i64" and r.dtypes["y"] == "f32"


def _case_facts(cid, g, error, resolved):
    """test_import_onnx.py's assertions on the other cases (refusal words, problems, sort order, rule outcomes),
    asserted on the oracle before its answer is pinned (audit parity-tests: the old file asserted these against fixed
    expectations; the pinned text alone would only compare the core with the oracle)."""
    if cid in fx.FIXTURES:
        _fixture_facts(cid, g, resolved)
    elif cid == "opset12":
        assert "opset 12" in str(error) and "version_converter" in str(error)
    elif cid == "ml_domain":
        assert error.problems == (("clf", "LinearClassifier",
                                   "domain 'ai.onnx.ml' is not supported (only the default ONNX domain is)"),)
        assert "clf (LinearClassifier)" in str(error)
    elif cid == "float8":
        assert error.problems[0][0] == "w8" and "float8e4m3fn" in error.problems[0][2]
    elif cid == "many":
        assert [p[0] for p in error.problems] == ["many.onnx", "w8", "trees"]
        assert str(error).startswith("3 items of many.onnx cannot be imported:")
    elif cid == "ext_escape":
        assert error.problems[0][0] == "w" and "outside the model's directory" in str(error)
    elif cid == "unsorted":
        assert [n.name for n in g.nodes] == ["first", "second"] and resolved[0].shapes["y"] == (2, 3)
    elif cid == "dyn_reshape":
        p = resolved[0].problems
        assert len(p) == 1 and p[0][:2] == ("dyn_reshape", "Reshape") and "data-dependent" in p[0][2]
        assert str(UnsupportedModel(g.source, p)).startswith("1 node of dyn.onnx cannot be imported:")
    elif cid == "no_rule":
        r = resolved[0]
        assert r.no_rule == ("up",) and not r.problems and "z" not in r.shapes
    elif cid == "junk0":
        assert isinstance(error, ValueError) and "not an ONNX model" in str(error)
    elif cid == "missing_file":
        assert isinstance(error, FileNotFoundError)


# ------------------------------------------------------------------------------------------------ the oracle

def expect_case(root, case):
    """{file name under expect/: text} of one case, the oracle run from `root` (the relative paths of the messages)."""
    os.chdir(root)
    cid, path, resolutions = case
    full = REL + "/" + path
    out = {}
    try:
        g = oracle.read(full)
    except (ValueError, OSError) as e:  # UnsupportedModel is a ValueError
        _case_facts(cid, None, e, [])
        out[f"{cid}.read"] = "refusal\n" + refusal_text(e) + "\n"
        return out
    out[f"{cid}.read"] = read_digest(g)
    resolved = []
    for k, shapes in enumerate(resolutions):
        resolved.append(resolve_oracle.resolve(g, shapes))
        out[f"{cid}.r{k}.shapes"] = shapes_text(shapes)
        out[f"{cid}.r{k}"] = resolve_digest(resolved[-1])
    _case_facts(cid, g, None, resolved)
    return out


def generate(root, jobs):
    """Write the models and every expectation under root/REL; return the list of files written (relative to REL)."""
    base = os.path.join(root, REL)
    if os.path.isdir(base):
        shutil.rmtree(base)
    os.makedirs(os.path.join(base, "expect"))
    cases = build(base)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(expect_case, [root] * len(cases), cases))
    for files in results:
        for fname, text in files.items():
            with open(os.path.join(base, "expect", fname), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
    with open(os.path.join(base, "cases.txt"), "w", encoding="utf-8", newline="\n") as fh:
        for (cid, path, _), files in zip(cases, results):
            # the resolutions `<cid>.r<k>` only (lane nf-rest, 2026-12-12: `<cid>.read` also starts with `<cid>.r`, so
            # every count was one too many and the check opened a `.r<n>.shapes` no case has)
            n = sum(1 for f in files if f.startswith(cid + ".r") and f[len(cid) + 2:].isdigit())
            fh.write(f"{cid} {path} {n}\n")
    written = []
    for here, _, files in os.walk(base):
        for f in files:
            written.append(os.path.relpath(os.path.join(here, f), base))
    return sorted(written)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="rewrite the repository's fixtures")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.write:
        files = generate(str(REPO), args.jobs)
        print(f"wrote {len(files)} files under {REL}; pack them: python3 tools/fixture_packs.py pack")
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        files = generate(scratch, args.jobs)
        differ = []
        for f in files:
            mine, theirs = os.path.join(scratch, REL, f), os.path.join(str(REPO), REL, f)
            if not os.path.isfile(theirs) or not filecmp.cmp(mine, theirs, shallow=False):
                differ.append(f)
        theirs_all = set()
        if os.path.isdir(os.path.join(str(REPO), REL)):
            for here, _, names in os.walk(os.path.join(str(REPO), REL)):
                for f in names:
                    theirs_all.add(os.path.relpath(os.path.join(here, f), os.path.join(str(REPO), REL)))
        extra = sorted(theirs_all - set(files))
    for f in differ:
        print("differs:", f)
    for f in extra:
        print("not written by the generator:", f)
    print(f"{len(files)} files, {len(differ)} differ, {len(extra)} extra")
    return 1 if differ or extra else 0


if __name__ == "__main__":
    sys.exit(main())
