# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's target of texts over several device launches (umap/text_target_device.mojo LAUNCH BOUNDS): the device column
against the host column, which fills each table in one go, word for word. The graph is a ring of five rows.

  LONG    2,100 characters by a rule, so 2,101 words a row of the table and more than UT_THREAD_CELLS cells a pair: every
          distance takes two launches under the bounds a fit has. a = "ab" 1,050 times; b = a with its first 500 characters
          replaced by "c" (500 edits: no "c" stands in a); c = a without its first character (1 edit); d = "d" 2,100 times.
          Three texts on ten stored edges are counted once a pair, four once an edge.
  SHORT   kitten, sitting, saturday, sunday under bounds of 16 words of rows and 18 cells a thread: a launch holds one
          distance or two and two rows of their tables."""
from std.memory import bitcast
from max.gpu.host import DeviceContext
from umap.host.text_target_host import host_text_intersection
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph
from umap.text_target import umap_text_dims
from umap.text_target_device import text_intersection

comptime _N = 5


def _ring() -> SparseFuzzySimplicialGraph:
    """Five rows, each joined to the two beside it, the edge i-j at 1 / (1 + i + j)."""
    var offsets: List[Int] = [0, 2, 4, 6, 8, 10]
    var indices: List[UInt32] = [1, 4, 0, 2, 1, 3, 2, 4, 0, 3]
    var values = List[Float32]()
    for i in range(_N):  # small-loop(five rows)
        for e in range(offsets[i], offsets[i + 1]):  # small-loop(two edges)
            values.append(Float32(1.0) / Float32(1 + i + Int(indices[e])))
    return SparseFuzzySimplicialGraph(_N, 3, List[Float32](), List[Float32](), List[Int](), List[UInt32](),
                                      List[Float32](), offsets^, indices^, values^)


def _form(codes: List[Int], texts: List[List[Int]]) -> List[Float32]:
    """umap/text_target.mojo THE FORM of rows that hold the texts `codes`."""
    var form = List[Float32]()
    for i in range(len(codes)):  # small-loop(five rows)
        form.append(Float32(codes[i]))
    form.append(Float32(len(texts)))
    for t in range(len(texts)):  # small-loop(the texts)
        form.append(Float32(len(texts[t])))
    for t in range(len(texts)):  # small-loop(the texts)
        for i in range(len(texts[t])):  # small-loop(one text's characters)
            form.append(Float32(texts[t][i]))
    var words = len(form) - len(codes)
    form.resize(len(codes) * umap_text_dims(len(codes), words), Float32(0.0))
    return form^


def _characters(text: String) -> List[Int]:
    var out = List[Int]()
    var bytes = text.as_bytes()
    for i in range(len(bytes)):  # small-loop(one short text)
        out.append(Int(bytes[i]))
    return out^


def _long(which: Int) -> List[Int]:
    """The texts a, b, c and d of the module note."""
    var out = List[Int]()
    for i in range(1 if which == 2 else 0, 2100):  # small-loop(one text's characters)
        if which == 3:
            out.append(100)
        elif which == 1 and i < 500:
            out.append(99)
        else:
            out.append(97 + i % 2)
    return out^


def _same(device: SparseFuzzySimplicialGraph, host: SparseFuzzySimplicialGraph, what: String) raises:
    if len(device.values) != len(host.values) or len(device.indices) != len(host.indices):
        raise Error("a target of texts: the columns keep other edges: " + what)
    for i in range(len(host.offsets)):  # small-loop(six offsets)
        if device.offsets[i] != host.offsets[i]:
            raise Error("a target of texts: the columns' offsets differ: " + what)
    for e in range(len(host.values)):  # small-loop(ten edges)
        if (device.indices[e] != host.indices[e]
                or bitcast[DType.uint32](device.values[e]) != bitcast[DType.uint32](host.values[e])):
            raise Error("a target of texts: edge " + String(e) + " differs between the columns: " + what)


def run_checks() raises:
    var ctx = DeviceContext()
    var graph = _ring()
    var long: List[List[Int]] = [_long(0), _long(1), _long(2)]
    var by_pairs = _form([0, 1, 2, 0, 1], long)
    _same(text_intersection(ctx, graph, by_pairs, 2.5), host_text_intersection(graph, by_pairs, 2.5), "long, by pairs")
    long.append(_long(3))
    var by_edges = _form([0, 1, 2, 3, 1], long)
    _same(text_intersection(ctx, graph, by_edges, 2.5), host_text_intersection(graph, by_edges, 2.5), "long, by edges")
    var short: List[List[Int]] = [_characters("kitten"), _characters("sitting"), _characters("sunday")]
    var few = _form([0, 1, 2, 0, 1], short)
    _same(text_intersection[16, 18](ctx, graph, few, 2.5), host_text_intersection(graph, few, 2.5), "short, by pairs")
    short.append(_characters("saturday"))
    var more = _form([0, 1, 2, 3, 1], short)
    _same(text_intersection[16, 18](ctx, graph, more, 2.5), host_text_intersection(graph, more, 2.5), "short, by edges")
