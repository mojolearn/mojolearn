# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's TARGET OF TEXTS ON THE CPU COLUMN (umap/text_target.mojo): the cells of umap/text_cells.mojo over the host's
cores, as umap/text_target_device.mojo launches them. Each task keeps one row of a table for the distances it counts, one
after another; every distance is a unit of its own, so the split moves no word."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from umap.host.sparse_graph_host import host_weighed_graph
from umap.sparse_graph_cells import UG_I32P, UG_WEIGHED, SparseFuzzySimplicialGraph
from umap.text_cells import ug_text_edits, ug_text_pair, ug_text_weight
from umap.text_target import umap_text_by_pairs, umap_text_third, umap_texts

#: the scalar operations of weighing one edge: a software binary64 exponential
comptime _WEIGHT_WORK = 512


@always_inline
def _words(list: List[Int32]) -> UG_I32P:
    """A list's words as the cells read them: the one place this file takes a pointer of them. The caller names the list
    after its last task."""
    return rebind[UG_I32P](list.unsafe_ptr())


def host_text_intersection(
    graph: SparseFuzzySimplicialGraph, target: List[Float32], scale: Float64
) raises -> SparseFuzzySimplicialGraph:
    """`text_intersection` (umap/text_target_device.mojo) on the host."""
    var n = graph.n_samples
    var texts = umap_texts(target, n)
    var classes = texts.classes()
    var longest = texts.longest
    var edges = len(graph.indices)
    var pairs = umap_text_by_pairs(classes, edges)
    var points = _words(texts.points)
    var starts = _words(texts.starts)
    var cells = min(longest * longest, 1 << 30)  # a distance's at most, held where its product with the units is exact
    # the distances once a pair of texts, when those are the fewer
    var table = List[Int32](length=classes * classes if pairs else 1, fill=Int32(0))
    var counted = _words(table)
    if pairs:
        var tasks = host_predict_task_count_work(classes, classes * classes * cells)

        def count(t: Int) {imm}:
            var row = List[Int32](length=longest + 1, fill=Int32(0))
            var held = _words(row)
            for a in range(t, classes, tasks):  # this task's texts, taken in turn: a later one has fewer pairs
                for b in range(a + 1, classes):
                    counted[unsafe_offset=ug_text_pair(a, b, classes)] = ug_text_edits(
                        points, starts, held, 0, 1, a, b, longest, 0, longest)
            _ = len(row)

        host_parallelize(count, tasks)
    var third = umap_text_third(longest)
    var rate = bitcast[DType.uint64](scale)
    var weights = graph.values.copy()
    var dst = host_list_ptr(weights)
    var tasks = host_predict_task_count_work(n, edges * (_WEIGHT_WORK if pairs else _WEIGHT_WORK + cells))
    var chunk = host_predict_chunk(n, tasks)

    def weigh(t: Int) {imm}:
        var row = List[Int32](length=1 if pairs else longest + 1, fill=Int32(0))
        var held = _words(row)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
            var a = Int(texts.codes[i])
            for e in range(graph.offsets[i], graph.offsets[i + 1]):
                var b = Int(texts.codes[Int(graph.indices[e])])
                var edits = Int32(0)
                if a != b:
                    if pairs:
                        edits = counted[unsafe_offset=ug_text_pair(a, b, classes)]
                    else:
                        edits = ug_text_edits(points, starts, held, 0, 1, a, b, longest, 0, longest)
                dst.unsafe_store(e, ug_text_weight(graph.values[e], a == b, edits, longest, third, rate))
        _ = len(row)

    host_parallelize(weigh, tasks)
    _ = len(table)  # read and written through their addresses above
    _ = len(texts.points)
    _ = len(texts.starts)
    return host_weighed_graph[UG_WEIGHED](graph, weights, List[Float32](), UInt64(0), UInt64(0))
