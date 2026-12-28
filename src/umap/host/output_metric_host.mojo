# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the CPU column's UMAP operations (umap/ops_entry_host.mojo); product, not only a check.
"""UMAP's LAYOUT AND TRANSFORM UNDER A NON-EUCLIDEAN OUTPUT METRIC ON THE CPU COLUMN: the twin of
umap/output_metric_device.mojo. Every numerical step is a cell of umap/output_metric_cells.mojo, the ONE body the
device's kernels call, run over the same words with the vertices, rows or coordinates of a pass split across the host's
cores in contiguous tasks (x_ann/host/ann_host_cells.mojo, the grain rule every host pass of UMAP takes). A vertex
writes its own row and reads the snapshot, and a transform's row its own, so the tasks' order moves nothing.

The caller made the layout's refusals and its graph (umap/host/umap_oracle.mojo `host_umap_layout_graph`); this file
imports nothing from that one, which calls it.

UNSAFE OPERATIONS: one recast in each of `_words_f`, `_words_u` and `_words_k`, a list's storage as the cells' pointer
type. Every list a pointer reads is named after the pass that reads it."""
from checks.numerics import ftz
from core.host_predict_threads import host_list_ptr, host_list_ptr_u32
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks
from umap.output_metric_cells import (
    OM_F32P, OM_U32P, om_epoch_vertex, om_order, om_ordered, om_refine_row, om_rescaled,
)
from umap.output_metric_words import OM_COUNT, OM_MAHALANOBIS, UmapOutput
from umap.transform_rows import TR_FLAGS, TR_OK, TR_U64P, tr_alpha, tr_raise, tr_row_refine_prep


@always_inline
def _words_f(x: List[Float32]) -> OM_F32P:
    """A list's storage as the cells' float32 pointer. The caller names the list after the pass that reads it."""
    return rebind[OM_F32P](host_list_ptr(x))


@always_inline
def _words_u(x: List[UInt32]) -> OM_U32P:
    """`_words_f` for a list of UInt32."""
    return rebind[OM_U32P](host_list_ptr_u32(x))


@always_inline
def _words_k(mut x: List[UInt64]) -> TR_U64P:
    """`_words_f` for a list of UInt64."""
    return rebind[TR_U64P](x.unsafe_ptr())


def _cost(output: UmapOutput, width: Int) -> Int:
    """Scalar operations of one distance with its gradient and factors, for the tasks' grain: some forty a coordinate
    through the software quotients, roots and powers (a squared width for mahalanobis), and the two powers."""
    return 200 + 40 * (width * width if output.code == OM_MAHALANOBIS else width)


def _rescale(mut start: List[Float32], width: Int):
    """The start laid into [0, 10] a column (the device's two launches): each column's least and greatest over the
    tasks' own, then the coordinates. An integer minimum and maximum: any split gives the same words."""
    var n = len(start) // width
    var tasks = ann_task_count(n, 4 * width)
    var span = List[Int32](capacity=2 * width * tasks)
    for _ in range(tasks):  # small-loop(two words a task and column)
        for _ in range(width):
            span.append(Int32(0x7FFFFFFF))
        for _ in range(width):
            span.append(Int32(-2147483648))
    var p = _words_f(start)
    var sp = span.unsafe_ptr()

    def spans(t: Int) {imm}:
        var rows = ann_span(t, tasks, n)
        var at = 2 * width * t
        for i in range(rows[0], rows[1]):  # this task's rows
            for c in range(width):
                var word = om_order(p.unsafe_load(i * width + c))
                sp.unsafe_store(at + c, min(sp.unsafe_load(at + c), word))
                sp.unsafe_store(at + width + c, max(sp.unsafe_load(at + width + c), word))

    ann_tasks(spans, tasks)
    for t in range(1, tasks):  # small-loop(two words a task and column)
        for c in range(width):
            span[c] = min(span[c], span[2 * width * t + c])
            span[width + c] = max(span[width + c], span[2 * width * t + width + c])

    def lays(t: Int) {imm}:
        var rows = ann_span(t, tasks, n)
        for i in range(rows[0], rows[1]):  # this task's rows
            for c in range(width):
                p.unsafe_store(i * width + c, om_rescaled(p.unsafe_load(i * width + c),
                                                          om_ordered(sp.unsafe_load(c)),
                                                          om_ordered(sp.unsafe_load(width + c))))

    ann_tasks(lays, tasks)
    _ = len(span)  # read through its address above
    _ = len(start)


def _epochs[METRIC: Int](first: OM_F32P, second: OM_F32P, offsets: OM_U32P, tails: OM_U32P, scaled: OM_F32P,
                         vals: OM_F32P, n: Int, width: Int, tasks: Int, n_epochs: Int, learning_rate: Float32,
                         rate: Int, two_b: Float32, push: Float32, a: Float32, arg: Float32, root: Float32,
                         slope: Float32, seed: UInt64):
    """`n_epochs` passes of one metric's vertex, the two embedding buffers swapped by parity."""
    for epoch in range(n_epochs):  # driver-loop: over the layout's epochs
        var alpha = learning_rate * Float32(Float64(n_epochs - epoch) / Float64(n_epochs))
        var src = first
        var dst = second
        if epoch % 2 == 1:
            src = second
            dst = first

        def moves(t: Int) {imm}:
            var span = ann_span(t, tasks, n)
            for v in range(span[0], span[1]):  # this task's vertices (the kernel's thread a vertex; the one body)
                om_epoch_vertex[METRIC](src, offsets, tails, scaled, dst, vals, v, n, width, epoch, alpha, rate,
                                        two_b, push, a, arg, root, slope, seed)

        ann_tasks(moves, tasks)


def host_om_layout(
    initial: List[Float32], row_offsets: List[UInt32], tails: List[UInt32], scaled: List[Float32], n_samples: Int,
    n_components: Int, n_epochs: Int, learning_rate: Float32, negative_rate: Int, repulsion: Float32, a: Float32,
    b: Float32, seed: UInt64, output: UmapOutput,
) raises -> List[Float32]:
    """THE LAYOUT under a non-euclidean output metric on the host (umap/output_metric_device.mojo `om_layout_device`)
    over the kept-edge graph `host_umap_layout_graph` made."""
    if len(tails) == 0:
        raise Error("UMAP device optimizer graph has no non-self edges")
    if n_samples > 2147483647 or n_epochs > 2147483647 or negative_rate > 2147483646:
        raise Error("UMAP device optimizer scalar exceeds kernel Int32 range")
    var n = n_samples
    var width = n_components
    var first = List[Float32](capacity=len(initial))
    for i in range(len(initial)):  # native data loop (the start's flush, as the euclidean layout's)
        first.append(ftz(initial[i]))
    if output.rescale:
        _rescale(first, width)
    var second = List[Float32](length=len(initial), fill=Float32(0.0))
    var vals = output.values.copy()
    if len(vals) == 0:
        vals.append(Float32(0.0))
    var two_b = Float32(2.0) * b
    var push = Float32(2.0) * repulsion * b
    var tasks = ann_task_count(n, (len(tails) // n + 1) * (min(negative_rate, 64) + 1) * _cost(output, width))
    comptime for code in range(1, OM_COUNT):  # the metric's body, chosen once a layout
        if output.code == code:
            _epochs[code](_words_f(first), _words_f(second), _words_u(row_offsets), _words_u(tails),
                          _words_f(scaled), _words_f(vals), n, width, tasks, n_epochs, learning_rate, negative_rate,
                          two_b, push, a, output.arg, output.root(), output.slope(), seed)
    # every list the cells' pointers read or wrote, named after the last pass
    _ = len(row_offsets)
    _ = len(tails)
    _ = len(scaled)
    _ = len(vals)
    if n_epochs % 2 == 0:
        _ = len(second)
        return first^
    _ = len(first)
    return second^


def _refine[METRIC: Int](
    coords: OM_F32P, emb: OM_F32P, idx: OM_U32P, weights: OM_F32P, scaled: TR_U64P, keys: TR_U64P, vals: OM_F32P,
    alphas: OM_F32P, mut codes: List[Int], rows: Int, k: Int, comps: Int, n_train: Int, epochs: Int, rate: Int,
    two_b: Float32, push: Float32, a: Float32, arg: Float32, root: Float32, slope: Float32, seed: UInt64,
):
    """Every row's refinement, the rows across the cores and a row's epochs inside its task (a row reads and writes its
    own coordinates and the still training rows); `codes[t]` task t's lowest refusal."""
    var tasks = len(codes)
    var cp = codes.unsafe_ptr()

    def refine(t: Int) {imm}:
        var span = ann_span(t, tasks, rows)
        var worst = TR_FLAGS
        for row in range(span[0], span[1]):  # this task's rows
            var ready = tr_row_refine_prep(idx, weights, scaled, keys, row, k)
            if ready != TR_OK:
                worst = min(worst, ready)
                continue
            for epoch in range(epochs):
                var status = om_refine_row[METRIC](
                    coords, emb, idx, scaled, keys.unsafe_load(row), vals, row, k, comps, n_train, epoch, epoch,
                    alphas.unsafe_load(epoch), rate, two_b, push, a, arg, root, slope, seed)
                if status != TR_OK:
                    worst = min(worst, status)
        cp.unsafe_store(t, worst)

    ann_tasks(refine, tasks)
    _ = len(codes)


def host_om_refine(
    initial: List[Float32], training: List[Float32], indices: List[UInt32], weights: List[Float32], rows: Int,
    n_train: Int, k: Int, components: Int, epochs: Int, a: Float32, b: Float32, seed: UInt64,
    learning_rate: Float32, repulsion: Float32, negative_rate: Int, output: UmapOutput,
) raises -> List[Float32]:
    """A TRANSFORM'S REFINEMENT under `output`'s metric on the host (umap/output_metric_device.mojo
    `om_refine_device`). The caller tested the scalars, the start and the training rows."""
    var result = initial.copy()
    var scaled = List[UInt64](length=rows * k, fill=UInt64(0))
    var keys = List[UInt64](length=rows, fill=UInt64(0))
    var vals = output.values.copy()
    if len(vals) == 0:
        vals.append(Float32(0.0))
    var two_b = Float32(2.0) * b
    var push = Float32(2.0) * repulsion * b
    var alphas = List[Float32](capacity=epochs)
    for epoch in range(epochs):  # small-loop(one word an epoch, read by every row)
        alphas.append(tr_alpha(epoch, epochs, learning_rate))
    var tasks = ann_task_count(rows, epochs * k * (160 + _cost(output, components) * (min(negative_rate, 64) + 1) // 4))
    var codes = List[Int](length=tasks, fill=TR_FLAGS)
    comptime for code in range(1, OM_COUNT):  # the metric's body, chosen once a transform
        if output.code == code:
            _refine[code](_words_f(result), _words_f(training), _words_u(indices), _words_f(weights),
                          _words_k(scaled), _words_k(keys), _words_f(vals), _words_f(alphas), codes, rows, k,
                          components, n_train, epochs, negative_rate, two_b, push, a, output.arg, output.root(),
                          output.slope(), seed)
    _ = len(alphas)
    _ = len(training)  # read or written through their addresses above
    _ = len(indices)
    _ = len(weights)
    _ = len(scaled)
    _ = len(keys)
    _ = len(vals)
    var worst = TR_FLAGS
    for t in range(tasks):  # small-loop(one word a task)
        worst = min(worst, codes[t])
    if worst < TR_FLAGS:
        tr_raise(worst)
    return result^
