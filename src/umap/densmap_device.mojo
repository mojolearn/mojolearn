# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""densMAP ON THE DEVICE (lane w1008, 2026-12-28): the launches of UMAP(densmap=True)'s layout and of the local radii
of UMAP(output_dens=True). Every kernel here is one call of a cell of umap/densmap_cells.mojo (the one body the CPU
column also runs, umap/host/densmap_host.mojo); this file holds the launches, their order and the buffers' lifetimes.

WHAT RUNS WHERE. Everything between the graph's upload and the embedding's download is on the device: the original
radii from the k-NN the graph was built from (which stays on the device from its search: `knn_i`, `knn_d`), their
standardization, and per epoch that carries the density term the embedding radii, their mean, spread and covariance
(blocked folds, the scalar words left in device memory where the epoch's kernel reads them: nothing comes to host
memory between epochs) and the epoch itself. The epochs before the term are the layout's own launches
(umap/optimizer_identical_device.mojo `umap_launch_epoch`), so a fit with dens_frac 0 or dens_lambda 0 runs exactly
the launches of a fit without densMAP.

LAUNCH BOUNDS (AGENTS.md: no loop on a device without a proven bound). A vertex's thread folds its own row (the graph
holds at most `umap_graph_capacity` edges) and, for a radius of the input space, k words of two k-NN rows an edge; a
block's thread and a final thread read at most `dm_block(n)` words (the least power of two whose square reaches n);
an epoch's thread does what the layout's own kernel does plus two reads of the density words an eligible edge. A
launch is one such pass; an epoch that carries the term is six launches, queued in order on the one context.

LIFETIMES. The density words, the graph's buffers and the two embedding buffers are locals of the one function that
launches over them; each is named after the wait that ends its last launch (AGENTS.md part 6). The k-NN buffers are
the caller's, lent for the call. UNSAFE OPERATIONS: `_dp` (umap/output_metric_device.mojo), a held buffer as a launch's pointer argument; the two
optional downloads of n radii go through core/hostptr.mojo `f32_ptr`, the operations table's own reading of an
address word."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.hostptr import f32_ptr
from umap.densmap_cells import (
    DM_F32P, DM_U32P, DM_RE, DM_RO, DM_S_MEAN_E, DM_S_MEAN_O, DM_WSUM, dm_blocks, dm_embed_row, dm_epoch_vertex,
    dm_fin_mean, dm_fin_spread_epoch, dm_fin_spread_original, dm_fin_weights, dm_part_spread, dm_part_sum,
    dm_part_weights, dm_radius_row, dm_scale_row, dm_words,
)
from umap.optimizer_identical_device import (
    UMAP_IDENTICAL_OPT_TPB, umap_embedding_home, umap_launch_epoch, umap_sparse_graph_to_device,
)
from umap.output_metric_device import _dp, om_layout_epochs
from umap.output_metric_words import OM_EUCLIDEAN, UmapOutput

comptime _TPB = 256
#: vertices at most: THE DENSITY WORDS (six words a vertex and a few more) are indexed by an Int32 in the kernels
comptime DENSMAP_MAX_VERTICES = 300000000


from core.launch_words import launch_tid as _tid


def dm_radius_kernel[SQUARED: Bool](offsets: DM_U32P, tails: DM_U32P, weights: DM_F32P, knn_i: DM_U32P,
                                    knn_d: DM_F32P, dst: DM_F32P, n_in: Int32, k_in: Int32, rad_at: Int32,
                                    wsum_at: Int32, floor: Float32):
    """One thread a vertex: `dm_radius_row`."""
    var v = _tid()
    if v < Int(n_in):
        dm_radius_row[SQUARED](offsets, tails, weights, knn_i, knn_d, dst, Int(rad_at), Int(wsum_at), v, Int(k_in),
                               floor)


def dm_part_weights_kernel(dens: DM_F32P, n_in: Int32):
    """One thread a block: `dm_part_weights`."""
    var blk = _tid()
    if blk < dm_blocks(Int(n_in)):
        dm_part_weights(dens, Int(n_in), blk)


def dm_fin_weights_kernel(dens: DM_F32P, n_in: Int32):
    """ONE thread: `dm_fin_weights`."""
    if _tid() == 0:
        dm_fin_weights(dens, Int(n_in))


def dm_part_sum_kernel(dens: DM_F32P, n_in: Int32, x_at: Int32):
    """One thread a block: `dm_part_sum`."""
    var blk = _tid()
    if blk < dm_blocks(Int(n_in)):
        dm_part_sum(dens, Int(x_at), Int(n_in), blk)


def dm_fin_mean_kernel(dens: DM_F32P, n_in: Int32, mean_word: Int32):
    """ONE thread: `dm_fin_mean`."""
    if _tid() == 0:
        dm_fin_mean(dens, Int(n_in), Int(mean_word))


def dm_part_spread_kernel(dens: DM_F32P, n_in: Int32, x_at: Int32, mean_word: Int32):
    """One thread a block: `dm_part_spread`."""
    var blk = _tid()
    if blk < dm_blocks(Int(n_in)):
        dm_part_spread(dens, Int(x_at), Int(n_in), blk, Int(mean_word))


def dm_fin_spread_original_kernel(dens: DM_F32P, n_in: Int32):
    """ONE thread: `dm_fin_spread_original`."""
    if _tid() == 0:
        dm_fin_spread_original(dens, Int(n_in))


def dm_fin_spread_epoch_kernel(dens: DM_F32P, n_in: Int32, var_shift: Float32):
    """ONE thread: `dm_fin_spread_epoch`."""
    if _tid() == 0:
        dm_fin_spread_epoch(dens, Int(n_in), var_shift)


def dm_scale_kernel(dens: DM_F32P, n_in: Int32):
    """One thread a vertex: `dm_scale_row`."""
    var v = _tid()
    if v < Int(n_in):
        dm_scale_row(dens, Int(n_in), v)


def dm_embed_kernel(source: DM_F32P, offsets: DM_U32P, tails: DM_U32P, scaled: DM_F32P, dens: DM_F32P, n_in: Int32,
                    width: Int32, a: Float32, b: Float32, floor: Float32):
    """One thread a vertex: `dm_embed_row`."""
    var v = _tid()
    if v < Int(n_in):
        dm_embed_row(source, offsets, tails, scaled, dens, Int(n_in), v, Int(width), a, b, floor)


def dm_epoch_kernel(source: DM_F32P, offsets: DM_U32P, tails: DM_U32P, scaled: DM_F32P, destination: DM_F32P,
                    dens: DM_F32P, n_in: Int32, width: Int32, epoch: Int32, alpha: Float32, rate: Int32,
                    neg2ab: Float32, rep2b: Float32, a: Float32, b: Float32, seed: UInt64, dens_lambda: Float32,
                    floor: Float32):
    """One thread a vertex: `dm_epoch_vertex`."""
    var v = _tid()
    if v < Int(n_in):
        dm_epoch_vertex(source, offsets, tails, scaled, destination, dens, v, Int(n_in), Int(width), Int(epoch),
                        alpha, Int(rate), neg2ab, rep2b, a, b, seed, dens_lambda, floor)


@always_inline
def _grid(units: Int, per: Int) -> Int:
    return (units + per - 1) // per


def _mean_and_spread(ctx: DeviceContext, p_dens: DM_F32P, n: Int, x_array: Int, mean_word: Int) raises:
    """The two blocked folds of one array of THE DENSITY WORDS over the vertices with an edge, queued: its count and
    mean (scalar word `mean_word`), then the blocks' sums of squared deviations and of its products with R. The
    caller queues the final launch that reads those partials."""
    var blocks = dm_blocks(n)
    ctx.enqueue_function[dm_part_sum_kernel](p_dens, Int32(n), Int32(x_array * n),
                                             grid_dim=_grid(blocks, _TPB), block_dim=_TPB)
    ctx.enqueue_function[dm_fin_mean_kernel](p_dens, Int32(n), Int32(mean_word), grid_dim=1, block_dim=1)
    ctx.enqueue_function[dm_part_spread_kernel](p_dens, Int32(n), Int32(x_array * n), Int32(mean_word),
                                                grid_dim=_grid(blocks, _TPB), block_dim=_TPB)


def densmap_layout_device(
    ctx: DeviceContext,
    initial: List[Float32],
    offsets: List[Int],
    indices: List[UInt32],
    values: List[Float32],
    mut knn_i: DeviceBuffer[DType.uint32],
    mut knn_d: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_neighbors: Int,
    n_components: Int,
    n_epochs: Int,
    learning_rate: Float32,
    negative_rate: Int,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
    dens_lambda: Float32,
    dens_frac: Float64,
    dens_var_shift: Float32,
    floor: Float32,
    rad_orig: Int,
    output: UmapOutput,
    there: Int = 0,
) raises -> List[Float32]:
    """THE LAYOUT OF A FIT WITH densmap OR output_dens (module note): the graph's validation and compaction as every
    layout makes them (`umap_sparse_graph_to_device`, its refusals in its words), the original radii from the n x
    n_neighbors k-NN on the device, then `n_epochs` epochs, the last `dens_frac` of them carrying the density term at
    weight `dens_lambda` (0: none carries it, and the epochs are the plain layout's), then the embedding's one
    download, or (`there` below 0) its copy into that slot (`umap_embedding_home`). `floor`: the least scaled weight of
    an edge the density quantities read (umap/params.mojo `UmapDensity.edge_floor`). `rad_orig` (0: not asked): the host address of n float32 the original log radii are
    downloaded into, NaN for a row the graph gives no neighbour. `output`: a non-euclidean output metric's epochs take
    the place of all of these (output_dens alone: densMAP refuses such a metric). The caller checked the scalars
    (umap/sparse_optimizer.mojo's refusals) and holds the k-NN buffers past the call."""
    var n = n_samples
    if n > DENSMAP_MAX_VERTICES:
        raise Error("ValueError: UMAP densmap and output_dens take at most " + String(DENSMAP_MAX_VERTICES)
            + " rows (the density words of a row are indexed by a 32-bit word on the device), got " + String(n))
    if n_samples < 2 or (n_components < 1 or n_components > 32):
        raise Error("UMAP device optimizer supports 1 to 32 dimensions")
    if len(initial) != n_samples * n_components:
        raise Error("UMAP device optimizer input shape mismatch")
    if n_epochs > 2147483647 or negative_rate > 2147483647:
        raise Error("UMAP device optimizer scalar exceeds kernel Int32 range")
    if n_epochs < 1 or not (learning_rate > Float32(0.0)) or negative_rate < 0:
        raise Error("UMAP device optimizer parameters are invalid")
    if len(knn_i) < n * n_neighbors or len(knn_d) < n * n_neighbors:
        raise Error("UMAP k-NN buffers do not match n_samples x n_neighbors")
    var neg2ab = -Float32(2.0) * a * b
    var rep2b = Float32(2.0) * repulsion * b
    var n_init = len(initial)
    var g = umap_sparse_graph_to_device(ctx, initial, offsets, indices, values, n, False)
    # shared handles (no data copy), distinct locals for the launches' pointers; g lives to the end
    var first = g.first.copy()
    var d_offsets = g.offsets.copy()
    var d_tails = g.tails.copy()
    var d_scaled = g.weights.copy()
    var second = ctx.enqueue_create_buffer[DType.float32](n_init)
    var dens = ctx.enqueue_create_buffer[DType.float32](dm_words(n))
    ctx.enqueue_memset(dens, Float32(0.0))
    var p_offsets = _dp(d_offsets)
    var p_tails = _dp(d_tails)
    var p_scaled = _dp(d_scaled)
    var p_dens = _dp(dens)
    var p_first = _dp(first)
    var p_second = _dp(second)
    var blocks = dm_blocks(n)
    # the original radii, the weights' total, the standardized radii: once per layout
    ctx.enqueue_function[dm_radius_kernel[True]](
        p_offsets, p_tails, p_scaled, _dp(knn_i), _dp(knn_d), p_dens, Int32(n), Int32(n_neighbors),
        Int32(DM_RO * n), Int32(DM_WSUM * n), floor, grid_dim=_grid(n, _TPB), block_dim=_TPB)
    ctx.enqueue_function[dm_part_weights_kernel](p_dens, Int32(n), grid_dim=_grid(blocks, _TPB), block_dim=_TPB)
    ctx.enqueue_function[dm_fin_weights_kernel](p_dens, Int32(n), grid_dim=1, block_dim=1)
    _mean_and_spread(ctx, p_dens, n, DM_RO, DM_S_MEAN_O)
    ctx.enqueue_function[dm_fin_spread_original_kernel](p_dens, Int32(n), grid_dim=1, block_dim=1)
    ctx.enqueue_function[dm_scale_kernel](p_dens, Int32(n), grid_dim=_grid(n, _TPB), block_dim=_TPB)
    var euclidean_epochs = n_epochs
    if output.code != OM_EUCLIDEAN:  # (the words' reader refused it with densmap: umap/ops_entry_words.mojo)
        om_layout_epochs(ctx, first, second, d_offsets, d_tails, d_scaled, n, n_components, n_epochs, learning_rate,
                         negative_rate, repulsion, a, b, seed, output)
        euclidean_epochs = 0
    for epoch in range(euclidean_epochs):  # driver-loop: over the layout's epochs
        # the serial schedule's alpha, in Float64 on the host, as every layout computes it
        var alpha = learning_rate * Float32(Float64(n_epochs - epoch) / Float64(n_epochs))
        var src = p_first
        var dst = p_second
        if epoch % 2 == 1:
            src = p_second
            dst = p_first
        # the last dens_frac of the epochs carry the term (umap-learn: (epoch + 1) / n_epochs > 1 - dens_frac)
        var carries = dens_lambda > Float32(0.0) and (
            Float64(epoch + 1) / Float64(n_epochs) > 1.0 - dens_frac)
        if not carries:
            umap_launch_epoch(ctx, src, p_offsets, p_tails, p_scaled, dst, n, n_components, epoch, alpha,
                              negative_rate, neg2ab, rep2b, a, b, seed)
            continue
        ctx.enqueue_function[dm_embed_kernel](src, p_offsets, p_tails, p_scaled, p_dens, Int32(n),
                                              Int32(n_components), a, b, floor,
                                              grid_dim=_grid(n, _TPB), block_dim=_TPB)
        _mean_and_spread(ctx, p_dens, n, DM_RE, DM_S_MEAN_E)
        ctx.enqueue_function[dm_fin_spread_epoch_kernel](p_dens, Int32(n), dens_var_shift, grid_dim=1, block_dim=1)
        ctx.enqueue_function[dm_epoch_kernel](
            src, p_offsets, p_tails, p_scaled, dst, p_dens, Int32(n), Int32(n_components), Int32(epoch), alpha,
            Int32(negative_rate), neg2ab, rep2b, a, b, seed, dens_lambda, floor,
            grid_dim=_grid(n, UMAP_IDENTICAL_OPT_TPB), block_dim=UMAP_IDENTICAL_OPT_TPB)
    var radii = dens.create_sub_buffer[DType.float32](DM_RO * n, n)
    if rad_orig != 0:
        ctx.enqueue_copy(dst_ptr=f32_ptr(rad_orig), src_buf=radii)
    var out = umap_embedding_home(ctx, first, second, n_init, n_epochs, there)  # (waits: every launch above is done)
    _ = radii^
    _ = dens^
    _ = second^
    _ = first^
    _ = d_offsets^
    _ = d_tails^
    _ = d_scaled^
    _ = g^
    _ = knn_i.unsafe_ptr()  # the caller's k-NN outlives the launches that read it
    _ = knn_d.unsafe_ptr()
    return out^


def densmap_radii_device(
    ctx: DeviceContext,
    seed_rows: List[Float32],
    offsets: List[Int],
    indices: List[UInt32],
    values: List[Float32],
    mut knn_i: DeviceBuffer[DType.uint32],
    mut knn_d: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_neighbors: Int,
    dst: Int,
) raises:
    """THE LOCAL RADII OF THE EMBEDDING (output_dens; umap/densmap_cells.mojo "reported radius": the mean distance, not
    its square, over every edge): the log radius of each of the n rows from the embedding's fuzzy graph (`offsets`,
    `indices`, `values`: its CSR) and the n x n_neighbors k-NN it was built from, on the device, downloaded into the
    n float32 at host address `dst`; NaN for a row the graph gives no neighbour. The graph goes up
    through the layout's own loader (`umap_sparse_graph_to_device`, which validates it
    and takes `seed_rows`, any finite rows of the n vertices, as the embedding it checks). Waits."""
    var n = n_samples
    if n > DENSMAP_MAX_VERTICES:
        raise Error("ValueError: UMAP densmap and output_dens take at most " + String(DENSMAP_MAX_VERTICES)
            + " rows (the density words of a row are indexed by a 32-bit word on the device), got " + String(n))
    if len(knn_i) < n * n_neighbors or len(knn_d) < n * n_neighbors:
        raise Error("UMAP k-NN buffers do not match n_samples x n_neighbors")
    var g = umap_sparse_graph_to_device(ctx, seed_rows, offsets, indices, values, n, False)
    var d_offsets = g.offsets.copy()
    var d_tails = g.tails.copy()
    var d_scaled = g.weights.copy()
    var words = ctx.enqueue_create_buffer[DType.float32](2 * n)
    ctx.enqueue_function[dm_radius_kernel[False]](
        _dp(d_offsets), _dp(d_tails), _dp(d_scaled), _dp(knn_i), _dp(knn_d), _dp(words), Int32(n),
        Int32(n_neighbors), Int32(0), Int32(n), Float32(0.0), grid_dim=_grid(n, _TPB), block_dim=_TPB)
    var radii = words.create_sub_buffer[DType.float32](0, n)
    ctx.enqueue_copy(dst_ptr=f32_ptr(dst), src_buf=radii)
    ctx.synchronize()
    _ = radii^
    _ = words^
    _ = d_offsets^
    _ = d_tails^
    _ = d_scaled^
    _ = g^
    _ = knn_i.unsafe_ptr()
    _ = knn_d.unsafe_ptr()
