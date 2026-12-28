# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's LAYOUT AND TRANSFORM UNDER A NON-EUCLIDEAN OUTPUT METRIC, ON THE DEVICE: the launches over the cells of
umap/output_metric_cells.mojo (the one body the CPU column also runs, umap/host/output_metric_host.mojo). Only a fit or
transform whose `output_metric` is not euclidean reaches this file; every other runs the launches it ran.

WHAT RUNS WHERE. The graph's validation and compaction and the start's test are the euclidean layout's
(umap/optimizer_identical_device.mojo `umap_sparse_graph_to_device`); then the start's rescale (two launches: each
column's least and greatest as order-free integer atomics, the coordinates laid into [0, 10]) and one launch an epoch,
queued in order; the embedding comes home once. Nothing is read between epochs. The metric's code chooses the kernel
once, before the first launch (`comptime for` over the codes): one compiled kernel a metric, no test of it on the
device.

LAUNCH BOUNDS. An epoch's thread folds its own vertex's row, each due edge with its negative samples, a metric's
distance over at most 32 columns (squared for mahalanobis): the euclidean kernel's loop with another distance. A
transform's thread does the same over its row's k neighbours.

LIFETIMES. Every buffer is a local of the function that launches over it, or its caller's for the call, and is named
after the wait that ends its last launch. UNSAFE OPERATIONS: `_dp`, a held buffer as a launch's pointer argument
(moved here from umap/densmap_device.mojo, which imports it back)."""
from std.atomic import Atomic
from max.gpu.host import DeviceBuffer, DeviceContext
from core.launch_words import launch_tid as _tid
from umap.optimizer_identical_device import (
    UMAP_IDENTICAL_OPT_TPB, _uc_upload_initial, umap_embedding_home, umap_sparse_graph_to_device,
)
from umap.output_metric_cells import (
    OM_F32P, OM_U32P, om_epoch_vertex, om_order, om_ordered, om_refine_row, om_rescaled,
)
from umap.output_metric_words import OM_COUNT, UmapOutput
from umap.transform_rows import TR_F32P, TR_OK, TR_U32P, TR_U64P, tr_alpha

comptime _TPB = 256
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _dp[dt: DType](buf: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A device buffer as a launch's argument: the one place this file takes a pointer. The caller holds the buffer
    past its own wait (tools/pointer_lifetime_lint.py follows the name)."""
    return MutPointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _grid(units: Int, per: Int) -> Int:
    return (units + per - 1) // per


def om_span_kernel(v: OM_F32P, span: _I32P, count: Int32, width: Int32):
    """One thread a coordinate: its column's least (span[c]) and greatest (span[width + c]) as `om_order` words."""
    var i = _tid()
    if i < Int(count):
        var c = i % Int(width)
        var word = om_order(v.unsafe_load(i))
        _ = Atomic.min(span.unsafe_offset(c), word)
        _ = Atomic.max(span.unsafe_offset(Int(width) + c), word)


def om_rescale_kernel(v: OM_F32P, span: _I32P, count: Int32, width: Int32):
    """One thread a coordinate: `om_rescaled` in place."""
    var i = _tid()
    if i < Int(count):
        var c = i % Int(width)
        v.unsafe_store(i, om_rescaled(v.unsafe_load(i), om_ordered(span.unsafe_load(c)),
                                      om_ordered(span.unsafe_load(Int(width) + c))))


def om_epoch_kernel[METRIC: Int](
    source: OM_F32P, offsets: OM_U32P, tails: OM_U32P, scaled: OM_F32P, destination: OM_F32P, vals: OM_F32P,
    n_in: Int32, width: Int32, epoch: Int32, alpha: Float32, rate: Int32, two_b: Float32, push: Float32, a: Float32,
    arg: Float32, root: Float32, slope: Float32, seed: UInt64,
):
    """One thread a vertex: `om_epoch_vertex`."""
    var v = _tid()
    if v < Int(n_in):
        om_epoch_vertex[METRIC](source, offsets, tails, scaled, destination, vals, v, Int(n_in), Int(width),
                                Int(epoch), alpha, Int(rate), two_b, push, a, arg, root, slope, seed)


def om_refine_kernel[METRIC: Int](
    coords: TR_F32P, emb: TR_F32P, idx: TR_U32P, scaled: TR_U64P, keys: TR_U64P, vals: OM_F32P, flags: _I32P,
    rows_in: Int32, k_in: Int32, comps: Int32, n_train: Int32, epoch: Int32, alpha: Float32, rate: Int32,
    two_b: Float32, push: Float32, a: Float32, arg: Float32, root: Float32, slope: Float32, seed: UInt64,
):
    """One thread a query row: `om_refine_row`; a refusal sets its flag (every writer stores the same 1)."""
    var row = _tid()
    if row >= Int(rows_in):
        return
    var status = om_refine_row[METRIC](coords, emb, idx, scaled, keys.unsafe_load(row), vals, row, Int(k_in),
                                       Int(comps), Int(n_train), Int(epoch), Int(epoch), alpha, Int(rate), two_b,
                                       push, a, arg, root, slope, seed)
    if status != TR_OK:
        flags.unsafe_store(status, Int32(1))


def _values_up(ctx: DeviceContext, output: UmapOutput) raises -> DeviceBuffer[DType.float32]:
    """The metric's values on the device (one word of 0 for a metric without any)."""
    if len(output.values) > 0:
        return _uc_upload_initial(ctx, output.values)
    var held = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_memset(held, Float32(0.0))
    return held^


def _epochs[METRIC: Int](
    ctx: DeviceContext, first: OM_F32P, second: OM_F32P, offsets: OM_U32P, tails: OM_U32P, scaled: OM_F32P,
    vals: OM_F32P, n: Int, width: Int, n_epochs: Int, learning_rate: Float32, rate: Int, two_b: Float32,
    push: Float32, a: Float32, arg: Float32, root: Float32, slope: Float32, seed: UInt64,
) raises:
    """`n_epochs` launches of one metric's kernel, the two embedding buffers swapped by parity."""
    for epoch in range(n_epochs):  # driver-loop: over the layout's epochs
        # the serial schedule's alpha, in Float64 on the host, as every layout computes it
        var alpha = learning_rate * Float32(Float64(n_epochs - epoch) / Float64(n_epochs))
        var src = first
        var dst = second
        if epoch % 2 == 1:
            src = second
            dst = first
        ctx.enqueue_function[om_epoch_kernel[METRIC]](
            src, offsets, tails, scaled, dst, vals, Int32(n), Int32(width), Int32(epoch), alpha, Int32(rate), two_b,
            push, a, arg, root, slope, seed,
            grid_dim=_grid(n, UMAP_IDENTICAL_OPT_TPB), block_dim=UMAP_IDENTICAL_OPT_TPB)


def om_layout_epochs(
    ctx: DeviceContext,
    mut first: DeviceBuffer[DType.float32],
    mut second: DeviceBuffer[DType.float32],
    mut d_offsets: DeviceBuffer[DType.uint32],
    mut d_tails: DeviceBuffer[DType.uint32],
    mut d_scaled: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    learning_rate: Float32,
    negative_rate: Int,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
    output: UmapOutput,
) raises:
    """THE EPOCHS under `output`'s metric over a graph and a start on the device (`first`; `second` of its size): the
    start's rescale when asked, then every epoch. After it the embedding is in `first` for an even count of epochs,
    else in `second` (`umap_embedding_home`). Waits, for the metric's values are this call's."""
    var width = n_components
    var count = n_samples * width
    var vals = _values_up(ctx, output)
    var span = ctx.enqueue_create_buffer[DType.int32](2 * width)
    if output.rescale:
        var least = span.create_sub_buffer[DType.int32](0, width)
        var greatest = span.create_sub_buffer[DType.int32](width, width)
        ctx.enqueue_memset(least, Int32(0x7FFFFFFF))
        ctx.enqueue_memset(greatest, Int32(-2147483648))
        ctx.enqueue_function[om_span_kernel](_dp(first), _dp(span), Int32(count), Int32(width),
                                             grid_dim=_grid(count, _TPB), block_dim=_TPB)
        ctx.enqueue_function[om_rescale_kernel](_dp(first), _dp(span), Int32(count), Int32(width),
                                                grid_dim=_grid(count, _TPB), block_dim=_TPB)
        _ = least^
        _ = greatest^
    var two_b = Float32(2.0) * b
    var push = Float32(2.0) * repulsion * b
    comptime for code in range(1, OM_COUNT):  # the metric's kernel, chosen once a layout
        if output.code == code:
            _epochs[code](ctx, _dp(first), _dp(second), _dp(d_offsets), _dp(d_tails), _dp(d_scaled), _dp(vals),
                          n_samples, width, n_epochs, learning_rate, negative_rate, two_b, push, a, output.arg,
                          output.root(), output.slope(), seed)
    ctx.synchronize()
    _ = vals^
    _ = span^


def om_layout_device(
    ctx: DeviceContext,
    initial: List[Float32],
    offsets: List[Int],
    indices: List[UInt32],
    values: List[Float32],
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    learning_rate: Float32,
    negative_rate: Int,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
    output: UmapOutput,
) raises -> List[Float32]:
    """THE LAYOUT under a non-euclidean output metric (module note). The caller checked the scalars
    (umap/sparse_optimizer.mojo `umap_layout_scalar_checks`) and the metric's words (`UmapOutput.check`)."""
    if n_samples > 2147483647 or n_epochs > 2147483647 or negative_rate > 2147483646:
        raise Error("UMAP device optimizer scalar exceeds kernel Int32 range")
    var n_init = len(initial)
    var g = umap_sparse_graph_to_device(ctx, initial, offsets, indices, values, n_samples, False)
    # shared handles (no data copy), distinct locals for the launches' pointers; g lives to the end
    var first = g.first.copy()
    var d_offsets = g.offsets.copy()
    var d_tails = g.tails.copy()
    var d_scaled = g.weights.copy()
    var second = ctx.enqueue_create_buffer[DType.float32](n_init)
    om_layout_epochs(ctx, first, second, d_offsets, d_tails, d_scaled, n_samples, n_components, n_epochs,
                     learning_rate, negative_rate, repulsion, a, b, seed, output)
    var embedding = umap_embedding_home(ctx, first, second, n_init, n_epochs)
    _ = second^
    _ = first^
    _ = d_offsets^
    _ = d_tails^
    _ = d_scaled^
    _ = g^
    return embedding^


def om_refine_device(
    ctx: DeviceContext,
    mut coords: DeviceBuffer[DType.float32],
    mut emb: DeviceBuffer[DType.float32],
    mut idx: DeviceBuffer[DType.uint32],
    mut scaled: DeviceBuffer[DType.uint64],
    mut keys: DeviceBuffer[DType.uint64],
    mut flags: DeviceBuffer[DType.int32],
    rows: Int,
    k: Int,
    comps: Int,
    n_train: Int,
    epochs: Int,
    learning_rate: Float32,
    rate: Int,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
    output: UmapOutput,
) raises:
    """A TRANSFORM'S REFINEMENT under `output`'s metric over umap/transform.mojo's prepared buffers: one launch an
    epoch, in place in `coords`; a refusal sets its word of `flags`, which the caller reads. Waits."""
    var vals = _values_up(ctx, output)
    var two_b = Float32(2.0) * b
    var push = Float32(2.0) * repulsion * b
    var root = output.root()
    var slope = output.slope()
    comptime for code in range(1, OM_COUNT):  # the metric's kernel, chosen once a transform
        if output.code == code:
            for epoch in range(epochs):  # driver-loop: over the refinement's epochs
                ctx.enqueue_function[om_refine_kernel[code]](
                    _dp(coords), _dp(emb), _dp(idx), _dp(scaled), _dp(keys), _dp(vals), _dp(flags), Int32(rows),
                    Int32(k), Int32(comps), Int32(n_train), Int32(epoch), tr_alpha(epoch, epochs, learning_rate),
                    Int32(rate), two_b, push, a, output.arg, root, slope, seed,
                    grid_dim=_grid(rows, UMAP_IDENTICAL_OPT_TPB), block_dim=UMAP_IDENTICAL_OPT_TPB)
    ctx.synchronize()
    _ = vals^
