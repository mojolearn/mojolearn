# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the CPU column's UMAP operations (umap/ops_entry_host.mojo); product, not only a check.
"""densMAP ON THE CPU COLUMN (lane w1008, 2026-12-28): UMAP(densmap=True)'s fit and the local radii of
UMAP(output_dens=True) on the host, the twin of umap/densmap_device.mojo and umap/densmap_fit.mojo. Every numerical
step is a cell of umap/densmap_cells.mojo, the ONE body the device's kernels call, run here over the same words
(the host lists' addresses as the cells' typed pointers) with the vertices or the blocks of a pass split across the
host's cores in contiguous tasks (x_ann/host/ann_host_cells.mojo, the grain rule every host pass of UMAP takes). A
pass's units are independent by construction (a vertex writes its own words, a block its own two partial words), so
the tasks' order moves nothing; the two finals of a fold are one call each, serial by nature: one fold of at most
`dm_block(n)` partials in block order, which is the designed order itself.

The stages and their order are the device's (umap/densmap_device.mojo `densmap_layout_device`): the layout's
refusals and graph (`host_umap_layout_graph`, the plain layout's own), the original radii, the weights' total, the
standardized radii, then the epochs, those before the density term being the plain layout's
(`host_umap_epoch`). So the two columns write the same embedding and the same radii, bit for bit.

UNSAFE OPERATIONS: none of this file's own but one recast in each of `_words_f` and `_words_u`, a list's storage as
the cells' pointer type (core/host_predict_threads.mojo `host_list_ptr`); the two optional copies of n radii go
through core/hostptr.mojo `f32_ptr`, the operations table's own reading of an address word. Every list a pointer
reads is named after the pass that reads it."""
from std.memory import unsafe_memcpy
from checks.numerics import ftz
from core.host_predict_threads import host_list_ptr, host_list_ptr_u32
from core.hostptr import f32_ptr
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks
from umap.densmap_cells import (
    DM_F32P, DM_U32P, DM_RE, DM_RO, DM_S_MEAN_E, DM_S_MEAN_O, DM_WSUM, dm_blocks, dm_embed_row, dm_epoch_vertex,
    dm_fin_mean, dm_fin_spread_epoch, dm_fin_spread_original, dm_fin_weights, dm_part_spread, dm_part_sum,
    dm_part_weights, dm_radius_row, dm_scale_row, dm_words,
)
from umap.graph_out import UmapFitOut, umap_publish_curve
from umap.host.output_metric_host import host_om_layout
from umap.host.sparse_graph_host import sparse_fuzzy_simplicial_graph
from umap.host.supplied_graph_host import host_umap_knn_csr_lists
from umap.host.umap_oracle import (
    _host_fitted_graph, host_umap_epoch, host_umap_fit_checks, host_umap_fit_initial, host_umap_layout_graph,
    host_umap_self_knn,
)
from umap.output_metric_words import OM_EUCLIDEAN, UmapOutput
from umap.params import UMAPParams, UmapDensity, umap_layout_epochs
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph
from umap.supplied_graph_cells import umap_knn_csr_shape_check, umap_supplied_fit_checks


@always_inline
def _words_f(x: List[Float32]) -> DM_F32P:
    """A list's storage as the cells' float32 pointer. The caller names the list after the pass that reads it."""
    return rebind[DM_F32P](host_list_ptr(x))


@always_inline
def _words_u(x: List[UInt32]) -> DM_U32P:
    """`_words_f` for a list of UInt32."""
    return rebind[DM_U32P](host_list_ptr_u32(x))


def _radius_pass[SQUARED: Bool](po: DM_U32P, pt: DM_U32P, pw: DM_F32P, pki: DM_U32P, pkd: DM_F32P, dst: DM_F32P,
                                n: Int, k: Int, rad_at: Int, wsum_at: Int, floor: Float32):
    """`dm_radius_row` of every vertex, the vertices split across the host's cores."""
    var tasks = ann_task_count(n, 4 * k * k)

    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for v in range(span[0], span[1]):  # this task's vertices (the kernel's thread a vertex; the one body)
            dm_radius_row[SQUARED](po, pt, pw, pki, pkd, dst, rad_at, wsum_at, v, k, floor)

    ann_tasks(task, tasks)


def _mean_and_spread(pd: DM_F32P, n: Int, x_array: Int, mean_word: Int):
    """The two blocked folds of one array of THE DENSITY WORDS (the device's `_mean_and_spread`): the blocks' sums and
    counts across the cores, the mean (one call), the blocks' squared deviations and products across the cores. The
    caller makes the final call that reads those partials."""
    var blocks = dm_blocks(n)
    var tasks = ann_task_count(blocks, n // blocks + 1)

    def sums(t: Int) {imm}:
        var span = ann_span(t, tasks, blocks)
        for blk in range(span[0], span[1]):  # this task's blocks
            dm_part_sum(pd, x_array * n, n, blk)

    ann_tasks(sums, tasks)
    dm_fin_mean(pd, n, mean_word)

    def spreads(t: Int) {imm}:
        var span = ann_span(t, tasks, blocks)
        for blk in range(span[0], span[1]):  # this task's blocks
            dm_part_spread(pd, x_array * n, n, blk, mean_word)

    ann_tasks(spreads, tasks)


def _original_pass(pd: DM_F32P, n: Int):
    """After the radii: the weights' total, the original radii's mean and spread, the standardized radii."""
    var blocks = dm_blocks(n)
    var tasks = ann_task_count(blocks, n // blocks + 1)

    def weights(t: Int) {imm}:
        var span = ann_span(t, tasks, blocks)
        for blk in range(span[0], span[1]):  # this task's blocks
            dm_part_weights(pd, n, blk)

    ann_tasks(weights, tasks)
    dm_fin_weights(pd, n)
    _mean_and_spread(pd, n, DM_RO, DM_S_MEAN_O)
    dm_fin_spread_original(pd, n)
    var vertex_tasks = ann_task_count(n, 4)

    def scales(t: Int) {imm}:
        var span = ann_span(t, vertex_tasks, n)
        for v in range(span[0], span[1]):  # this task's vertices
            dm_scale_row(pd, n, v)

    ann_tasks(scales, vertex_tasks)


def _dens_epoch(src: DM_F32P, dst: DM_F32P, po: DM_U32P, pt: DM_U32P, ps: DM_F32P, pd: DM_F32P, n: Int, width: Int,
                degree: Int, epoch: Int, alpha: Float32, rate: Int, neg2ab: Float32, rep2b: Float32, a: Float32,
                b: Float32, seed: UInt64, dens_lambda: Float32, var_shift: Float32, floor: Float32):
    """ONE EPOCH THAT CARRIES THE DENSITY TERM: the embedding radii of the snapshot, their mean, spread and
    covariance, then every vertex of the epoch (`dm_epoch_vertex`), the vertices split across the host's cores.
    `degree`: the mean edges a vertex, for the tasks' grain."""
    var tasks = ann_task_count(n, (degree + 1) * (width + 8) * (rate + 2))

    def radii(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for v in range(span[0], span[1]):  # this task's vertices
            dm_embed_row(src, po, pt, ps, pd, n, v, width, a, b, floor)

    ann_tasks(radii, tasks)
    _mean_and_spread(pd, n, DM_RE, DM_S_MEAN_E)
    dm_fin_spread_epoch(pd, n, var_shift)

    def moves(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for v in range(span[0], span[1]):  # this task's vertices (the kernel's thread a vertex; the one body)
            dm_epoch_vertex(src, po, pt, ps, dst, pd, v, n, width, epoch, alpha, rate, neg2ab, rep2b, a, b, seed,
                            dens_lambda, floor)

    ann_tasks(moves, tasks)


def host_densmap_layout(
    initial: List[Float32],
    graph: SparseFuzzySimplicialGraph,
    knn_i: List[UInt32],
    knn_d: List[Float32],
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
) raises -> List[Float32]:
    """THE LAYOUT OF A FIT WITH densmap OR output_dens on the host (umap/densmap_device.mojo
    `densmap_layout_device`, the same stages over the same words). `knn_i`, `knn_d`: the self-first n x n_neighbors
    k-NN the graph was built from. `floor`: the least scaled weight of an edge the density quantities read
    (umap/params.mojo `UmapDensity.edge_floor`). `rad_orig` (0: not asked): the host address of n float32 the original
    log radii are copied into."""
    var n = n_samples
    var row_offsets = List[UInt32]()
    var tails = List[UInt32]()
    var scaled = List[Float32]()
    host_umap_layout_graph(initial, graph, n, n_components, n_epochs, learning_rate, negative_rate, repulsion, a, b,
                           row_offsets, tails, scaled)
    # the layout's own refusals after its graph (umap/host/umap_oracle.mojo `host_optimize_csr_layout`)
    if len(tails) == 0:
        raise Error("UMAP device optimizer graph has no non-self edges")
    if n > 2147483647 or n_epochs > 2147483647 or negative_rate > 2147483647:
        raise Error("UMAP device optimizer scalar exceeds kernel Int32 range")
    if len(tails) > 4294967295:
        raise Error("UMAP device optimizer edge count exceeds CSR UInt32 range")
    if len(knn_i) < n * n_neighbors or len(knn_d) < n * n_neighbors:
        raise Error("UMAP k-NN buffers do not match n_samples x n_neighbors")
    var neg2ab = -Float32(2.0) * a * b
    var rep2b = Float32(2.0) * repulsion * b
    var first = List[Float32](capacity=len(initial))
    for i in range(len(initial)):  # native data loop (the start's flush, as the plain layout's)
        first.append(ftz(initial[i]))
    var second = List[Float32](length=len(initial), fill=Float32(0.0))
    var dens = List[Float32](length=dm_words(n), fill=Float32(0.0))
    var po = _words_u(row_offsets)
    var pt = _words_u(tails)
    var ps = _words_f(scaled)
    var pd = _words_f(dens)
    var p_first = _words_f(first)
    var p_second = _words_f(second)
    _radius_pass[True](po, pt, ps, _words_u(knn_i), _words_f(knn_d), pd, n, n_neighbors, DM_RO * n, DM_WSUM * n, floor)
    _original_pass(pd, n)
    var degree = len(tails) // n
    # a non-euclidean output metric's epochs take the place of all of these (output_dens alone: the words' reader
    # refused such a metric with densmap)
    var euclidean_epochs = n_epochs if output.code == OM_EUCLIDEAN else 0
    for epoch in range(euclidean_epochs):  # driver-loop: over the layout's epochs
        var alpha = learning_rate * Float32(Float64(n_epochs - epoch) / Float64(n_epochs))
        # the last dens_frac of the epochs carry the term (umap-learn: (epoch + 1) / n_epochs > 1 - dens_frac)
        var carries = dens_lambda > Float32(0.0) and (
            Float64(epoch + 1) / Float64(n_epochs) > 1.0 - dens_frac)
        if not carries:
            if epoch % 2 == 0:
                host_umap_epoch(first, row_offsets, tails, scaled, second, n, n_components, epoch, alpha,
                                negative_rate, neg2ab, rep2b, a, b, seed)
            else:
                host_umap_epoch(second, row_offsets, tails, scaled, first, n, n_components, epoch, alpha,
                                negative_rate, neg2ab, rep2b, a, b, seed)
            continue
        if epoch % 2 == 0:
            _dens_epoch(p_first, p_second, po, pt, ps, pd, n, n_components, degree, epoch, alpha, negative_rate,
                        neg2ab, rep2b, a, b, seed, dens_lambda, dens_var_shift, floor)
        else:
            _dens_epoch(p_second, p_first, po, pt, ps, pd, n, n_components, degree, epoch, alpha, negative_rate,
                        neg2ab, rep2b, a, b, seed, dens_lambda, dens_var_shift, floor)
    if rad_orig != 0:
        unsafe_memcpy(dest=f32_ptr(rad_orig), src=dens.unsafe_ptr().unsafe_offset(DM_RO * n),
                      count=n)
    # every list the cells' pointers read or wrote, named after the last pass
    _ = len(row_offsets)
    _ = len(tails)
    _ = len(scaled)
    _ = len(dens)
    _ = len(knn_i)
    _ = len(knn_d)
    if output.code != OM_EUCLIDEAN:
        _ = len(first)
        _ = len(second)
        return host_om_layout(initial, row_offsets, tails, scaled, n, n_components, n_epochs, learning_rate,
                              negative_rate, repulsion, a, b, seed, output)
    if n_epochs % 2 == 0:
        _ = len(second)
        return first^
    _ = len(first)
    return second^


def host_densmap_radii(
    graph: SparseFuzzySimplicialGraph,
    knn_i: List[UInt32],
    knn_d: List[Float32],
    n_samples: Int,
    n_neighbors: Int,
    dst: Int,
) raises:
    """THE LOCAL RADII OF THE EMBEDDING on the host (umap/densmap_device.mojo `densmap_radii_device`): the log radius
    (the mean distance, not its square) of each row from the embedding's fuzzy graph and the n x n_neighbors k-NN it
    was built from, into the n float32 at host address `dst`; NaN for a row the graph gives no
    neighbour. The graph's kept edges are the layout's (`host_umap_layout_graph`, which validates the graph)."""
    var n = n_samples
    if len(knn_i) < n * n_neighbors or len(knn_d) < n * n_neighbors:
        raise Error("UMAP k-NN buffers do not match n_samples x n_neighbors")
    var row_offsets = List[UInt32]()
    var tails = List[UInt32]()
    var scaled = List[Float32]()
    # (the loader's scalar words are a layout's: none is read for the radii, and its start is any finite rows)
    var seed_rows = List[Float32](length=n, fill=Float32(0.0))
    host_umap_layout_graph(seed_rows, graph, n, 1, 1, Float32(1.0), 0, Float32(0.0), Float32(1.0), Float32(1.0),
                           row_offsets, tails, scaled)
    var words = List[Float32](length=2 * n, fill=Float32(0.0))
    _radius_pass[False](_words_u(row_offsets), _words_u(tails), _words_f(scaled), _words_u(knn_i), _words_f(knn_d),
                        _words_f(words), n, n_neighbors, 0, n, Float32(0.0))
    unsafe_memcpy(dest=f32_ptr(dst), src=words.unsafe_ptr(), count=n)
    _ = len(row_offsets)
    _ = len(tails)
    _ = len(scaled)
    _ = len(words)
    _ = len(knn_i)
    _ = len(knn_d)


def host_densmap_embedding_radii(embedding: List[Float32], n_samples: Int, n_components: Int, n_neighbors: Int,
                                 dst: Int) raises:
    """output_dens' radii of the embedding (umap-learn: the fuzzy simplicial set of the embedding's own n_neighbors
    nearest neighbours under the euclidean distance, at that function's defaults, mix 1 and local connectivity 1),
    into the n float32 at host address `dst`. The radius is the mean distance, as umap-learn reports it here
    (umap/densmap_cells.mojo "reported radius")."""
    var ep = UMAPParams(n_neighbors=n_neighbors, n_components=2)
    ep.validate(n_samples)
    var distances = List[Float32](length=n_samples * n_neighbors, fill=Float32(0.0))
    var indices = List[UInt32](length=n_samples * n_neighbors, fill=UInt32(0))
    host_umap_self_knn(embedding, n_samples, n_components, ep, distances, indices)
    var graph = sparse_fuzzy_simplicial_graph(indices, distances, n_samples, n_neighbors, ep.set_op_mix_ratio,
                                              ep.local_connectivity)
    host_densmap_radii(graph, indices, distances, n_samples, n_neighbors, dst)


def _host_densmap_fit_layout(
    var graph: SparseFuzzySimplicialGraph, knn_i: List[UInt32], knn_d: List[Float32], n_samples: Int,
    params: UMAPParams, dens: UmapDensity, given: Bool, initial_given: List[Float32], target: List[Float32],
    target_kind: Int, target_dims: Int, target_n_neighbors: Int, target_weight: Float32, fit_out: UmapFitOut,
) raises -> List[Float32]:
    """Everything of a density fit after the data's graph (`host_umap_fit_layout` with the density layout in the
    place of the plain one): the supervised intersection, the start, the curve, the layout."""
    graph = _host_fitted_graph(graph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                               target_weight, fit_out)
    var initial = host_umap_fit_initial(graph, params, given, initial_given, fit_out)
    var ab = params.curve()
    umap_publish_curve(ab[0], ab[1], fit_out)
    return host_densmap_layout(
        initial, graph, knn_i, knn_d, n_samples, params.n_neighbors, params.n_components,
        umap_layout_epochs(params.n_epochs, n_samples, dens.densmap), params.learning_rate,
        params.negative_sample_rate, params.repulsion_strength, ab[0], ab[1], params.random_seed, dens.weight(),
        dens.fraction(), dens.dens_var_shift, dens.edge_floor(params.n_epochs, n_samples), dens.rad_orig,
        params.output,
    )


def host_densmap_fit_transform(
    x_rowmajor: List[Float32], n_samples: Int, n_features: Int, params: UMAPParams, dens: UmapDensity,
    initial_given: List[Float32], target: List[Float32], target_kind: Int, target_dims: Int,
    target_n_neighbors: Int, target_weight: Float32, fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP's fit with densmap or output_dens on the host: `host_umap_fit_transform`'s refusals and graph (the k-NN
    kept in this call's lists, which the density layout reads), then the density layout. The radii of the embedding
    are the caller's next call (`host_densmap_embedding_radii`, after its own finite test of the embedding)."""
    dens.validate()
    host_umap_fit_checks(len(x_rowmajor), n_samples, n_features, params, len(initial_given))
    var distances = List[Float32](length=n_samples * params.n_neighbors, fill=Float32(0.0))
    var indices = List[UInt32](length=n_samples * params.n_neighbors, fill=UInt32(0))
    host_umap_self_knn(x_rowmajor, n_samples, n_features, params, distances, indices)
    var graph = sparse_fuzzy_simplicial_graph(indices, distances, n_samples, params.n_neighbors,
                                              params.set_op_mix_ratio, params.local_connectivity)
    return _host_densmap_fit_layout(graph^, indices, distances, n_samples, params, dens, len(initial_given) > 0,
                                    initial_given, target, target_kind, target_dims, target_n_neighbors,
                                    target_weight, fit_out)


def host_densmap_fit_from_knn_csr(
    indptr: Int, indices: Int, data: Int, n_samples: Int, nnz: Int, params: UMAPParams, dens: UmapDensity,
    initial_given: List[Float32], target: List[Float32], target_kind: Int, target_dims: Int,
    target_n_neighbors: Int, target_weight: Float32, fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP's fit from a supplied k-NN distance graph (metric='precomputed') with densmap or output_dens on the host:
    `host_umap_fit_from_knn_csr`'s refusals, k-NN and graph, then the density layout over that k-NN (the supplied
    distances are the input space's)."""
    dens.validate()
    var n = n_samples
    umap_supplied_fit_checks(n, params, len(initial_given))
    var k = params.n_neighbors
    umap_knn_csr_shape_check(n, k, nnz)
    var distances = List[Float32](length=n * k, fill=Float32(0.0))
    var neighbours = List[UInt32](length=n * k, fill=UInt32(0))
    host_umap_knn_csr_lists(indptr, indices, data, n, nnz, k, distances, neighbours)
    var graph = sparse_fuzzy_simplicial_graph(neighbours, distances, n, k, params.set_op_mix_ratio,
                                              params.local_connectivity)
    return _host_densmap_fit_layout(graph^, neighbours, distances, n, params, dens, len(initial_given) > 0,
                                    initial_given, target, target_kind, target_dims, target_n_neighbors,
                                    target_weight, fit_out)
