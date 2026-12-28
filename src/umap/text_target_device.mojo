# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's TARGET OF TEXTS ON THE DEVICE (umap/text_target.mojo): the launches over the cells of umap/text_cells.mojo, which
the CPU column also runs (umap/host/text_target_host.mojo). Only a fit with `target_metric='string'` reaches this file.

WHAT RUNS WHERE. The edit distances, one thread a unit: a pair of texts when the pairs are no more than the edges, else
an edge (`umap_text_by_pairs`); then one launch weighs every edge; then the pass every supervised target ends with drops
the exact zeros and resets the local connectivity (umap/sparse_graph.mojo `ug_weighed_device`). The table of one distance
is a chain by its mathematics, each cell after the three before it; the units are independent and are what runs side by
side.

THE TABLES' ROWS. A distance keeps one row of its table, the shorter text's length + 1 words: far more than a kernel's
frame may hold (AGENTS.md part 6), so the rows of a launch's threads stand in one device buffer, thread t's word j at
j x threads + t, neighbours in memory for neighbouring threads.

LAUNCH BOUNDS, from the units, the longest text and the cost of a cell alone. A launch takes as many units as
UT_ROW_WORDS words of rows hold, and as many rows of their tables as keep the launch under SLICE_STEPS_INTEGER cells and
one thread under UT_THREAD_CELLS; the row in the buffer carries a table from one launch to the next. So no launch is long
enough for macOS to end it, whatever the length of the texts. The Apple column waits between two launches
(gemm/launch_slices.mojo). Which cells a launch covers moves no word. No text is too long for the device: the longest
the form takes (16777215 characters; a longer one is refused in words where the labels are read) has one row of 64 MiB
here, and a text is never cut.

LIFETIMES. Every buffer is a local of the function that launches over it, or its caller's for the call, and is named
after the wait that ends its last launch. UNSAFE OPERATIONS: one, the address a list is copied to the device from
(`_up`); the launches take their buffers through umap/output_metric_device.mojo `_dp`, and the kernels read their words
through umap/text_cells.mojo `TextWords`."""
from std.memory import bitcast
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.launch_words import launch_tid as _tid
from gemm.launch_slices import SLICE_STEPS_INTEGER
from max.gpu.host import DeviceBuffer, DeviceContext
from umap.output_metric_device import _dp
from umap.sparse_graph import UgDeviceCsr, _ug_blocks, _ug_csr_up, ug_row_ids_kernel, ug_weighed_device
from umap.sparse_graph_cells import UG_F32P, UG_I32P, UG_TPB, UG_U32P, UG_WEIGHED, SparseFuzzySimplicialGraph
from umap.text_cells import TextInts, TextReals, ug_text_edits, ug_text_of, ug_text_pair, ug_text_weight
from umap.text_target import umap_text_by_pairs, umap_text_third, umap_texts

#: the words of the tables' rows one launch holds (64 MiB); a single unit whose row is longer has a launch of its own
comptime UT_ROW_WORDS = 1 << 24
#: the cells one thread fills in a launch: a chain, each cell a few reads of device memory
comptime UT_THREAD_CELLS = 1 << 22


def ug_text_edits_kernel[PAIRS: Bool](
    codes: UG_I32P, erow: UG_U32P, col: UG_U32P, starts: UG_I32P, points: UG_I32P, rows: UG_I32P, edits: UG_I32P,
    first: Int32, units: Int32, classes: Int32, longest: Int32, lo: Int32, hi: Int32,
):
    """One thread a unit, first + t: rows lo .. hi - 1 of the table of its two texts (`ug_text_edits`). PAIRS: the unit
    is a place of the classes x classes table, of which only the places a < b are pairs; else an edge of the graph."""
    var t = _tid()
    if t >= Int(units):
        return
    var unit = Int(first) + t
    var a: Int
    var b: Int
    comptime if PAIRS:
        a = unit // Int(classes)
        b = unit % Int(classes)
        if a >= b:
            return
    else:
        a = ug_text_of(codes, erow, unit)
        b = ug_text_of(codes, col, unit)
        if a == b:
            return
    var counted = TextInts(edits)
    counted[unit] = ug_text_edits(points, starts, rows, t, Int(units), a, b, Int(longest), Int(lo), Int(hi))


def ug_text_weigh_kernel[PAIRS: Bool](
    codes: UG_I32P, erow: UG_U32P, col: UG_U32P, edits: UG_I32P, val: UG_F32P, edges: Int32, classes: Int32,
    longest: Int32, third: UInt64, scale: UInt64,
):
    """One thread an edge: its value scaled in place by its texts' distance (`ug_text_weight`)."""
    var e = _tid()
    if e >= Int(edges):
        return
    var a = ug_text_of(codes, erow, e)
    var b = ug_text_of(codes, col, e)
    var counted = TextInts(edits)
    var count = Int32(0)
    if a != b:
        comptime if PAIRS:
            count = counted[ug_text_pair(a, b, Int(classes))]
        else:
            count = counted[e]
    var weights = TextReals(val)
    weights[e] = ug_text_weight(weights[e], a == b, count, Int(longest), third, scale)


def _up(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    """A list's words on the device: one bulk copy. The caller holds the list past its own wait."""
    var held = ctx.enqueue_create_buffer[DType.int32](len(words))
    ctx.enqueue_copy(dst_buf=held, src_ptr=words.unsafe_ptr())
    return held^


def _weigh[PAIRS: Bool, ROW_WORDS: Int, THREAD_CELLS: Int](
    ctx: DeviceContext,
    mut codes: DeviceBuffer[DType.int32],
    mut erow: DeviceBuffer[DType.uint32],
    mut starts: DeviceBuffer[DType.int32],
    mut points: DeviceBuffer[DType.int32],
    mut src: UgDeviceCsr,
    classes: Int,
    longest: Int,
    scale: Float64,
) raises:
    """Every edge of the graph scaled in place: the distances of the units, then the edges."""
    var edges = src.nnz
    var units = classes * classes if PAIRS else edges
    var width = longest + 1
    var most = max(min(units, ROW_WORDS // width), 1)
    var deep = max(min(THREAD_CELLS, SLICE_STEPS_INTEGER // most) // width, 1)
    var edits = ctx.enqueue_create_buffer[DType.int32](max(units, 1))
    var rows = ctx.enqueue_create_buffer[DType.int32](most * width)
    var at = 0
    while at < units:  # driver-loop: over the launches' units
        var here = min(most, units - at)
        var lo = 0
        while lo < longest:  # driver-loop: over the launches' rows of the tables
            var hi = min(lo + deep, longest)
            ctx.enqueue_function[ug_text_edits_kernel[PAIRS]](
                _dp(codes), _dp(erow), _dp(src.col), _dp(starts), _dp(points), _dp(rows), _dp(edits), Int32(at),
                Int32(here), Int32(classes), Int32(longest), Int32(lo), Int32(hi),
                grid_dim=_ug_blocks(here), block_dim=UG_TPB,
            )
            comptime if TARGET_HAS_APPLE_GPU:
                ctx.synchronize()
            lo = hi
        at += here
    ctx.enqueue_function[ug_text_weigh_kernel[PAIRS]](
        _dp(codes), _dp(erow), _dp(src.col), _dp(edits), _dp(src.val), Int32(edges), Int32(classes),
        Int32(longest), umap_text_third(longest), bitcast[DType.uint64](scale),
        grid_dim=_ug_blocks(edges), block_dim=UG_TPB,
    )
    ctx.synchronize()
    _ = edits^
    _ = rows^


def text_intersection[ROW_WORDS: Int = UT_ROW_WORDS, THREAD_CELLS: Int = UT_THREAD_CELLS](
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, target: List[Float32], scale: Float64
) raises -> SparseFuzzySimplicialGraph:
    """umap-learn's `discrete_metric_simplicial_set_intersection` under the metric 'string', on the device: each edge
    scaled by exp(-scale d) of its rows' texts (`target`: umap/text_target.mojo THE FORM), exact zeros eliminated, then
    the reset. The two bounds are parameters for the check that cuts short texts into many launches
    (umap/checks/text_slices_check.mojo); a fit takes them as they stand."""
    var n = graph.n_samples
    var texts = umap_texts(target, n)
    var src = _ug_csr_up(ctx, graph)
    var classes = texts.classes()
    var codes = _up(ctx, texts.codes)
    var starts = _up(ctx, texts.starts)
    var points = _up(ctx, texts.points)
    var erow = ctx.enqueue_create_buffer[DType.uint32](max(src.nnz, 1))
    ctx.enqueue_function[ug_row_ids_kernel](
        _dp(src.off), _dp(erow), Int32(n), grid_dim=_ug_blocks(n), block_dim=UG_TPB,
    )
    if umap_text_by_pairs(classes, src.nnz):
        _weigh[True, ROW_WORDS, THREAD_CELLS](ctx, codes, erow, starts, points, src, classes, texts.longest, scale)
    else:
        _weigh[False, ROW_WORDS, THREAD_CELLS](ctx, codes, erow, starts, points, src, classes, texts.longest, scale)
    # (`_weigh` waited: the launches over these, and the copies out of the lists, are done)
    _ = len(texts.codes)
    _ = len(texts.starts)
    _ = len(texts.points)
    _ = codes^
    _ = starts^
    _ = points^
    _ = erow^
    var no_target = ctx.enqueue_create_buffer[DType.float32](1)
    var out = ug_weighed_device[UG_WEIGHED](ctx, graph, src, no_target, UInt64(0), UInt64(0))
    _ = no_target^
    _ = src^
    return out^
