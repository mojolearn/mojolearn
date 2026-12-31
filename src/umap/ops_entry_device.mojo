# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the UMAP entry (umap/neighbors_entry_table_umap.mojo
has its operations and layouts)."""
from std.memory import unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import f32_ptr, read_f32
from core.neural_context import process_ctx
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.math import ceildiv
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from umap.neighbors_entry_table_umap import (
    UMAP_OP_FIT, UMAP_OP_FIT_EX, UMAP_OP_TRANSFORM, UMAP_OP_ROWS_READ, UMAP_OP_GRAPH, UMAP_OP_FIT_GRAPH, umap_ops_check_spans,
    UMAP_OP_FIT_KNN,
)
from umap.supplied_graph import umap_fit_from_knn_csr, umap_fit_from_connectivities
from metrics.metrics_entries_impl import device_finite_f32_list
from umap.estimator import fit_transform as umap_fit_transform
from umap.sparse_estimator import sparse_fit_transform, sparse_fit_transform_device
from umap.transform import transform as umap_transform, transform_device as umap_transform_device
from max.gpu.host import DeviceBuffer
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_store_into
from umap.disconnection import UMAP_NAN, umap_isolated_rows
from umap.params import UMAPParams
from core.resident_upload_count import handoff_crossing_note
from core.fold_x_word import fold_x_slot
from metrics.metrics_store import metrics_store_buffer
from umap.ops_entry_words import (
    UmapWordPtr, UmapFloatPtr, umap_fit_config, umap_fit_ex_config, umap_transform_config, umap_graph_config, umap_fit_graph_config,
    umap_fit_supplied_config,
)
from umap.graph_out import UmapFitOut
from umap.graph_out import UmapKnnOut  # lane w530-t16
from umap.sparse_estimator import umap_neighbors_graph_device, umap_fit_graph
# lane w1008: the fit with densmap or output_dens (operation UMAP_OP_FIT_DENS)
from umap.neighbors_entry_table_umap import UMAP_OP_DISTINCT, UMAP_OP_FIT_DENS
from umap.distinct_rows_device import umap_distinct_device
from umap.ops_entry_words import umap_fit_dens_config, umap_fit_dens_words
from umap.densmap_fit import (
    densmap_embedding_radii, densmap_fit_from_knn_csr, densmap_fit_transform, densmap_fit_transform_device,
)

#: The metrics image's ONE process-lifetime DeviceContext: the same slot name
#: metrics/estimator.mojo and the spectral modules use, so UMAP and the other
#: metrics entries share the one context.
comptime UMAP_DEVCTX_SLOT = "MojolearnMetricsContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnMetricsContextFastV3"


def _load(address: Int, n: Int) raises -> List[Float32]:
    # The binding's `_load_f32`.
    return read_f32(address, max(0, n))


def _device_finite(values: List[Float32]) raises -> Bool:
    # The binding's `_device_finite_f32`: one device scan, one status word.
    if len(values) == 0:
        return True
    return device_finite_f32_list(process_ctx[UMAP_DEVCTX_SLOT](), values)


def _store(output: MutPointer[Float32, MutUntrackedOrigin], values: List[Float32]):
    # The binding's `_store_f32_list`: one memcpy, no per-value loop.
    if len(values) > 0:
        unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
    _ = len(values)


comptime _SW_TPB = 256
comptime _SW_U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _SW_I32P = MutPointer[Int32, MutAnyOrigin]


def umap_words_differ_kernel(x: _SW_U32P, y: _SW_U32P, flag: _SW_I32P, count: Int32):
    """flag[0] = 1 when any of the first `count` 32-bit words differ (the bytes compare of `mani_same_words`)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        if x.unsafe_load(t) != y.unsafe_load(t):
            flag.unsafe_store(0, Int32(1))


def _same_words_device(ctx: DeviceContext, x: DeviceBuffer[DType.float32], y: DeviceBuffer[DType.float32],
                       count: Int) raises -> Bool:
    """`x.tobytes() == y.tobytes()` over the first `count` words, on the device: one launch, one word home."""
    if count <= 0:
        return True
    var dflag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(dflag, Int32(0))
    ctx.enqueue_function[umap_words_differ_kernel](
        _SW_U32P(unsafe_from_address=Int(x.unsafe_ptr())), _SW_U32P(unsafe_from_address=Int(y.unsafe_ptr())),
        _SW_I32P(unsafe_from_address=Int(dflag.unsafe_ptr())), Int32(count),
        grid_dim=ceildiv(count, _SW_TPB), block_dim=_SW_TPB,
    )
    var hflag = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=hflag, src_buf=dflag)
    ctx.synchronize()
    var differ = hflag.unsafe_ptr().unsafe_load(0) != Int32(0)
    _ = hflag^
    _ = dflag^
    _ = x.unsafe_ptr()
    _ = y.unsafe_ptr()
    return not differ


def _isolated_list(config: UMAPParams, n: Int) -> List[Int32]:
    """Where a cut fit's rows without an edge are flagged (umap/disconnection.mojo `umap_mark_isolated`); empty for every
    other fit."""
    return List[Int32](length=n + 1 if config.cuts() else 0, fill=Int32(0))


def umap_isolated_kernel(flags: _SW_I32P, coords: MutPointer[Float32, MutAnyOrigin], n_in: Int32, width_in: Int32):
    """The flagged rows' coordinates NaN, a thread a word."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n_in) * Int(width_in) and flags.unsafe_load(t // Int(width_in)) != Int32(0):
        coords.unsafe_store(t, UMAP_NAN)


def _isolated_there(ctx: DeviceContext, alone: List[Int32], word: Int, n: Int, width: Int) raises:
    """`umap_isolated_rows` of an embedding in the slot `word` names: its words into a buffer, the launch, and back, on the
    device; nothing for a fit without a cut or without such a row."""
    if len(alone) == 0 or alone[0] == Int32(0):
        return
    var words = n * width
    var coords = ctx.enqueue_create_buffer[DType.float32](words)
    fold_x_fill(ctx, coords, word, words)
    var flags = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=flags, src_ptr=alone.unsafe_ptr() + 1)
    ctx.enqueue_function[umap_isolated_kernel](
        flags.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(width),
        grid_dim=ceildiv(words, _SW_TPB), block_dim=_SW_TPB,
    )
    fold_x_store_into(ctx, word, coords, words)  # (waits)
    _ = coords^
    _ = flags^
    _ = len(alone)


def _rows_buffer(ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """A row block's device buffer: a metrics-store slot (negative word), or the host words uploaded once."""
    if word < 0:
        return metrics_store_buffer(fold_x_slot(word), count)
    var buf = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=f32_ptr(word))
    return buf^


def umap_ops_device_run(operation: Int, a: UmapWordPtr, na: Int, p: UmapWordPtr, np: Int,
                        f: UmapFloatPtr) raises -> Int:
    # THE DISPATCH ORDER (lane zero-cost-existing-1, 2026-11-28): the released operations are tested first, in the
    # release's order (FIT 1 compare, FIT_EX 2, the transform 3 as its fall-through). The two new operations
    # (ids 4 and 5) share the rows read's test as one range (`>= UMAP_OP_ROWS_READ`, the layout check admitted
    # only ids 0 .. 5): the fits and the transform pay the release's compares, the rows read (once per
    # fold-fitted state) one more, and only the graph operations pay their own.
    if operation == UMAP_OP_FIT:
        var config = umap_fit_config(p, np, f)
        config.answer_there = min(a[unsafe_offset=1], 0)  # (lane w1144: a hand-off slot's word; the layout leaves it there)
        var n = p[unsafe_offset=0]
        var d = p[unsafe_offset=1]
        var output = f32_ptr(a[unsafe_offset=1])
        var ctx = process_ctx[UMAP_DEVCTX_SLOT]()
        var embedding: List[Float32]
        if a[unsafe_offset=0] < 0:
            # THE SLOT FORM (lane vdf-scope-cluster7): X is a metrics-store slot (a fold taken on the device);
            # the same body as the host form after its upload, so the same bits.
            var fo = UmapFitOut.of(a, na, 2)
            var d_x = metrics_store_buffer(fold_x_slot(a[unsafe_offset=0]), n * d)
            embedding = sparse_fit_transform_device(ctx, d_x, n, d, config, out_indptr=fo.indptr,
                                                    out_indices=fo.indices, out_data=fo.data, out_ab=fo.ab)
            _ = d_x^
        else:
            var fo = UmapFitOut.of(a, na, 2)
            var x = _load(a[unsafe_offset=0], n * d)
            embedding = umap_fit_transform(ctx, x, n, d, config, out_indptr=fo.indptr, out_indices=fo.indices,
                                           out_data=fo.data, out_ab=fo.ab)
        ctx.synchronize()
        if config.answer_there < 0:
            return config.n_components
        if len(embedding) != n * config.n_components:
            raise Error("UMAP returned an unexpected embedding shape")
        if not _device_finite(embedding):
            raise Error("UMAP returned a non-finite embedding")
        _store(output, embedding)
        return config.n_components
    if operation == UMAP_OP_FIT_EX:
        var config = umap_fit_ex_config(a, p, np, f)
        config.answer_there = min(a[unsafe_offset=1], 0)  # (lane w1144, as above)
        var fo = UmapFitOut.of(a, na, 4)
        var n = p[unsafe_offset=0]
        var d = p[unsafe_offset=1]
        var tkind = p[unsafe_offset=8]
        var tdims = p[unsafe_offset=9]
        var tk = p[unsafe_offset=10]
        var tw = Float32(f[unsafe_offset=9])
        var init_addr = a[unsafe_offset=2]
        var target_addr = a[unsafe_offset=3]
        var init = List[Float32]()
        if init_addr != 0:
            init = _load(init_addr, n * config.n_components)
            if not _device_finite(init):
                raise Error("UMAP initial embedding must be finite")
        var target = List[Float32]()
        if tkind != 0 and config.target_there == 0:  # (lane w1144: else y stays in its slot)
            target = _load(target_addr, n * tdims)
        var output = f32_ptr(a[unsafe_offset=1])
        var alone = _isolated_list(config, n)
        config.isolated_at = Int(alone.unsafe_ptr()) if len(alone) > 0 else 0
        var embedding = List[Float32]()
        if a[unsafe_offset=0] < 0:
            # THE SLOT FORM (lane vdf-scope-cluster7): X is a metrics-store slot.
            var d_x = metrics_store_buffer(fold_x_slot(a[unsafe_offset=0]), n * d)
            with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
                embedding = sparse_fit_transform_device(ctx, d_x, n, d, config, init, target, tkind, tdims, tk, tw,
                                                        fo.indptr, fo.indices, fo.data, fo.ab)
            _ = d_x^
        else:
            var x = _load(a[unsafe_offset=0], n * d)
            with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
                embedding = sparse_fit_transform(ctx, x, n, d, config, init, target, tkind, tdims, tk, tw,
                                                 fo.indptr, fo.indices, fo.data, fo.ab)
        if config.answer_there < 0:
            _isolated_there(process_ctx[UMAP_DEVCTX_SLOT](), alone, config.answer_there, n, config.n_components)
            return config.n_components
        if len(embedding) != n * config.n_components:
            raise Error("UMAP returned an unexpected embedding shape")
        if not _device_finite(embedding):
            raise Error("UMAP returned a non-finite embedding")
        umap_isolated_rows(embedding, alone, config.n_components)
        _store(output, embedding)
        return config.n_components
    if operation >= UMAP_OP_ROWS_READ:
        if operation == UMAP_OP_ROWS_READ:
            # a metrics-store row slot into host words (a fold-fitted state's first export of its rows)
            if a[unsafe_offset=0] >= 0:
                raise Error("umap ops: a rows read takes a store slot word")
            var count = p[unsafe_offset=0]
            if count > 0:
                var ctx = process_ctx[UMAP_DEVCTX_SLOT]()
                var held = metrics_store_buffer(fold_x_slot(a[unsafe_offset=0]), count)
                var head = held.create_sub_buffer[DType.float32](0, count)
                ctx.enqueue_copy(dst_ptr=f32_ptr(a[unsafe_offset=1]), src_buf=head)
                ctx.synchronize()
                _ = head^
                _ = held^
            return count
        if operation == UMAP_OP_GRAPH:
            # `mojolearn.neighbors_graph` (lane sc-ann-1-umap): the rows go up once, UMAP's own graph body, the two CSRs
            # into the caller's arrays. Rows lent on the device (lane w911a) come as a hand-off word (core/
            # fold_x_word.mojo: the store every function's lent array is a slot of, not the metrics store the fits' words
            # name; no caller ever sent this operation one of those) and are copied there; the distances' three
            # addresses may be hand-off words too (`umap_neighbors_graph_device`).
            var gconfig = umap_graph_config(p, f)
            var gn = p[unsafe_offset=0]
            var gd = p[unsafe_offset=1]
            var gctx = process_ctx[UMAP_DEVCTX_SLOT]()
            var gx = gctx.enqueue_create_buffer[DType.float32](max(gn * gd, 1))
            if gn * gd > 0:
                fold_x_fill(gctx, gx, a[unsafe_offset=0], gn * gd)
            var edges = umap_neighbors_graph_device(gctx, gx, gn, gd, gconfig, a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                                                    UmapFitOut(a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], 0))
            _ = gx^
            return edges
        if operation >= UMAP_OP_FIT_KNN:
            # the fits from a supplied graph (lane sc-umap-graph-1, ids 6 and 7; the layout check admitted no
            # other id above 5). The one compare above is the only step `graph_`'s operation gains.
            if operation == UMAP_OP_FIT_DENS:
                # the fit with densmap or output_dens (lane w1008, id 8): one compare more for the supplied-graph
                # fits, none for any other operation
                return _fit_dens_device(a, p, np, f)
            if operation == UMAP_OP_DISTINCT:  # (lane w1289d, id 9)
                if a[unsafe_offset=0] < 0:
                    raise Error("umap ops: the distinct rows are found among host rows (a store slot word was sent)")
                umap_distinct_device(process_ctx[UMAP_DEVCTX_SLOT](), a[unsafe_offset=0], p[unsafe_offset=0],
                                     p[unsafe_offset=1], a[unsafe_offset=1])
                return p[unsafe_offset=0]
            return _fit_supplied_device(operation, a, p, np, f)
        # UMAP_OP_FIT_GRAPH: `UMAP.graph_` read after a fit (lane sc-leftovers-1): the fit's graph body over the
        # fit's words.
        if a[unsafe_offset=0] < 0:
            raise Error("umap ops: the fitted graph reads host rows only (a store slot word was sent)")
        var fgconfig = umap_fit_graph_config(a, p, np, f)
        var fgn = p[unsafe_offset=0]
        var fgd = p[unsafe_offset=1]
        var fgkind = p[unsafe_offset=8]
        var fgdims = p[unsafe_offset=9]
        var fgx = _load(a[unsafe_offset=0], fgn * fgd)
        var fgtarget = List[Float32]()
        if fgkind != 0 and fgconfig.target_there == 0:
            fgtarget = _load(a[unsafe_offset=1], fgn * fgdims)
        var fgedges = 0
        # lane w530-t16: the nine-address form asks the graph's k-NN, sigmas and rhos too (one compare otherwise)
        var fgknn = UmapKnnOut(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8]) if na == 9 else UmapKnnOut.none()
        fgknn.check_whole()  # lane w611a: asked, all four destinations named
        with process_ctx[UMAP_DEVCTX_SLOT]() as fgctx:
            fgedges = umap_fit_graph(fgctx, fgx, fgn, fgd, fgconfig, fgtarget, fgkind, fgdims, p[unsafe_offset=10], Float32(f[unsafe_offset=9]),
                                     UmapFitOut(a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], 0), fgknn)
        return fgedges
    # UMAP_OP_TRANSFORM (the layout check refused any other id)
    var config = umap_transform_config(p, np, f)
    var n = p[unsafe_offset=0]
    var rows = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var fitted = _load(a[unsafe_offset=1], n * config.n_components)
    # (audit w1042a) a negative dst word is a hand-off slot's (core/fold_x_word.mojo): the refined coordinates go into it on
    # the device, tested there (umap/transform.mojo), and no word of them comes here
    var there = min(a[unsafe_offset=3], 0)
    var embedding = List[Float32]()
    if a[unsafe_offset=0] < 0 or a[unsafe_offset=2] < 0:
        # THE SLOT FORM (lane vdf-scope-cluster7): the training rows (a fitted-rows slot) and / or the queries (a
        # fold slot) are metrics-store slots; a host word of the other goes up once. `transform_device` is the
        # host form's own body after its uploads.
        var ctx = process_ctx[UMAP_DEVCTX_SLOT]()
        var dx = _rows_buffer(ctx, a[unsafe_offset=0], n * d)
        var dq = _rows_buffer(ctx, a[unsafe_offset=2], rows * d)
        if rows == n and _same_words_device(ctx, dx, dq, n * d):
            # the member's same-input reuse (`umap_transform_reuses_fit`), made here on the device words
            embedding = fitted.copy()
            if there < 0:  # (the state's own host words: up once, counted)
                var up = ctx.enqueue_create_buffer[DType.float32](len(embedding))
                ctx.enqueue_copy(dst_buf=up, src_ptr=embedding.unsafe_ptr())
                fold_x_emit(ctx, up, there, len(embedding))  # (waits)
                handoff_crossing_note()
                _ = up^
        else:
            embedding = umap_transform_device(ctx, dx, dq, fitted, n, rows, d, config, there)
        _ = dx^
        _ = dq^
    else:
        var training = _load(a[unsafe_offset=0], n * d)
        var queries = _load(a[unsafe_offset=2], rows * d)
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            embedding = umap_transform(ctx, training, fitted, queries, n, rows, d, config, there)
    if there < 0:
        return config.n_components
    if len(embedding) != rows * config.n_components:
        raise Error("UMAP transform returned an unexpected shape")
    if not config.cuts() and not _device_finite(embedding):  # (a cut one was tested before its NaN rows were set)
        raise Error("UMAP transform returned a non-finite embedding")
    _store(f32_ptr(a[unsafe_offset=3]), embedding)
    return config.n_components


def _fit_supplied_device(operation: Int, a: UmapWordPtr, p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> Int:
    """UMAP_OP_FIT_KNN / UMAP_OP_FIT_CONN (core/neighbors_entry_table_umap.mojo): the fit's refusals over its
    words, the given start checked finite on the device as UMAP_OP_FIT_EX checks it, the entry's body
    (umap/supplied_graph.mojo), the embedding's checks and store as the fits make them."""
    var config = umap_fit_supplied_config(a, p, np, f)
    config.answer_there = min(a[unsafe_offset=0], 0)  # (lane w1179: a hand-off slot's word; the layout leaves it there)
    var n = p[unsafe_offset=0]
    var tkind = p[unsafe_offset=8]
    var tdims = p[unsafe_offset=9]
    var nnz = p[unsafe_offset=12]
    var init = List[Float32]()
    if a[unsafe_offset=1] != 0:
        init = _load(a[unsafe_offset=1], n * config.n_components)
        if not _device_finite(init):
            raise Error("UMAP initial embedding must be finite")
    var fo = UmapFitOut(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9])
    var output = f32_ptr(a[unsafe_offset=0])
    var alone = _isolated_list(config, n)
    config.isolated_at = Int(alone.unsafe_ptr()) if len(alone) > 0 else 0
    var embedding = List[Float32]()
    if operation == UMAP_OP_FIT_KNN:
        var target = List[Float32]()
        if tkind != 0 and config.target_there == 0:
            target = _load(a[unsafe_offset=2], n * tdims)
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            embedding = umap_fit_from_knn_csr(ctx, a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], n, nnz, config, init, target, tkind, tdims,
                                              p[unsafe_offset=10], Float32(f[unsafe_offset=9]), fo)
    else:
        if tkind != 0:
            raise Error("ValueError: UMAP fitted from a connectivities graph takes no target y")
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            embedding = umap_fit_from_connectivities(ctx, a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], n, nnz, config, init, fo)
    if config.answer_there < 0:
        _isolated_there(process_ctx[UMAP_DEVCTX_SLOT](), alone, config.answer_there, n, config.n_components)
        return config.n_components
    if len(embedding) != n * config.n_components:
        raise Error("UMAP returned an unexpected embedding shape")
    if not _device_finite(embedding):
        raise Error("UMAP returned a non-finite embedding")
    umap_isolated_rows(embedding, alone, config.n_components)
    _store(output, embedding)
    return config.n_components


def _fit_dens_device(a: UmapWordPtr, p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> Int:
    """UMAP_OP_FIT_DENS (umap/neighbors_entry_table_umap.mojo; lane w1008): the fit's refusals over its words and the
    density words' in umap-learn's, the given start checked finite on the device as UMAP_OP_FIT_EX checks it, the
    density fit from the supplied k-NN distance graph, from a store slot or from host rows (umap/densmap_fit.mojo),
    the embedding's checks as the fits make them, then the embedding's radii when asked, and the store."""
    var config = umap_fit_dens_config(a, p, np, f)
    config.answer_there = min(a[unsafe_offset=1], 0)  # (lane w1179, as above)
    var dens = umap_fit_dens_words(a, p, f, config)
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var tkind = p[unsafe_offset=8]
    var tdims = p[unsafe_offset=9]
    var tk = p[unsafe_offset=10]
    var tw = Float32(f[unsafe_offset=9])
    var init = List[Float32]()
    if a[unsafe_offset=2] != 0:
        init = _load(a[unsafe_offset=2], n * config.n_components)
        if not _device_finite(init):
            raise Error("UMAP initial embedding must be finite")
    var target = List[Float32]()
    if tkind != 0 and config.target_there == 0:
        target = _load(a[unsafe_offset=3], n * tdims)
    var fo = UmapFitOut(a[unsafe_offset=10], a[unsafe_offset=11], a[unsafe_offset=12], a[unsafe_offset=4])
    var output = f32_ptr(a[unsafe_offset=1])
    var alone = _isolated_list(config, n)
    config.isolated_at = Int(alone.unsafe_ptr()) if len(alone) > 0 else 0
    var embedding = List[Float32]()
    if a[unsafe_offset=7] != 0:
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            embedding = densmap_fit_from_knn_csr(ctx, a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], n,
                                                 p[unsafe_offset=12], config, dens, init, target, tkind, tdims, tk,
                                                 tw, fo)
    elif a[unsafe_offset=0] < 0:
        # THE SLOT FORM: X is a metrics-store slot (a fold taken on the device)
        var d_x = metrics_store_buffer(fold_x_slot(a[unsafe_offset=0]), n * d)
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            embedding = densmap_fit_transform_device(ctx, d_x, n, d, config, dens, init, target, tkind, tdims, tk, tw,
                                                     fo)
        _ = d_x^
    elif a[unsafe_offset=0] != 0:
        var x = _load(a[unsafe_offset=0], n * d)
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            embedding = densmap_fit_transform(ctx, x, n, d, config, dens, init, target, tkind, tdims, tk, tw, fo)
    else:
        raise Error("umap ops: a density fit reads X or a k-NN distance graph (neither was sent)")
    var there = config.answer_there
    if there >= 0 and len(embedding) != n * config.n_components:
        raise Error("UMAP returned an unexpected embedding shape")
    if there >= 0 and not _device_finite(embedding):  # (one in a slot was tested as it was left there)
        raise Error("UMAP returned a non-finite embedding")
    if dens.rad_emb != 0:
        with process_ctx[UMAP_DEVCTX_SLOT]() as ctx:
            densmap_embedding_radii(ctx, embedding, n, config.n_components, config.n_neighbors, dens.rad_emb, there)
    if there >= 0:
        umap_isolated_rows(embedding, alone, config.n_components)  # (after the radii, which umap-learn reads before it too)
        _store(output, embedding)
    else:
        _isolated_there(process_ctx[UMAP_DEVCTX_SLOT](), alone, there, n, config.n_components)
    return config.n_components


from core.device_work_lock import DeviceWorkHold, device_work_entry


def umap_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _umap_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _umap_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        umap_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = UmapWordPtr(unsafe_from_address=aa)
        var p = UmapWordPtr(unsafe_from_address=pp)
        var f = UmapFloatPtr(unsafe_from_address=ff)
        var r = UmapWordPtr(unsafe_from_address=result)
        r[] = umap_ops_device_run(operation, a, na, p, np, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
