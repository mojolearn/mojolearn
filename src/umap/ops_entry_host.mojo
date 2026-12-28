# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the UMAP operations table
(core/neighbors_entry_table_umap.mojo): the host UMAP bodies of the CPU
metrics binding (bindings/_mojolearn_metrics_host.mojo), over
`umap/host/umap_oracle.mojo`, with the same refusals and words. Both the
table entry and the binding's Python exports (`umap_fit_transform`,
`umap_fit_transform_ex`, `umap_transform`, kept for the unconverted callers
named there) run `umap_ops_host_words`. Called with the GIL already
released; no Python.
"""
from std.memory import unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import f32_ptr, read_f32
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from umap.neighbors_entry_table_umap import (
    UMAP_OP_FIT, UMAP_OP_FIT_EX, UMAP_OP_TRANSFORM, UMAP_OP_ROWS_READ, UMAP_OP_GRAPH, UMAP_OP_FIT_GRAPH, umap_ops_check_layout, umap_ops_check_spans,
    UMAP_OP_FIT_KNN,
)
from metrics.host.metrics_host_entries_impl import require_finite_f32
from umap.host.umap_oracle import host_umap_fit_transform, host_umap_transform, host_umap_neighbors_graph, host_umap_fit_graph
from umap.host.supplied_graph_host import host_umap_fit_from_knn_csr, host_umap_fit_from_connectivities
from umap.graph_out import UmapFitOut
from umap.graph_out import UmapKnnOut  # lane w530-t16
# lane w1008: the fit with densmap or output_dens (operation UMAP_OP_FIT_DENS)
from umap.neighbors_entry_table_umap import UMAP_OP_FIT_DENS
from umap.ops_entry_words import umap_fit_dens_config, umap_fit_dens_words
from umap.host.densmap_host import (
    host_densmap_embedding_radii, host_densmap_fit_from_knn_csr, host_densmap_fit_transform,
)
from umap.ops_entry_words import (
    UmapWordPtr, UmapFloatPtr, umap_fit_config, umap_fit_ex_config, umap_transform_config, umap_graph_config, umap_fit_graph_config,
    umap_fit_supplied_config,
)


def _store(output: MutPointer[Float32, MutUntrackedOrigin], values: List[Float32]):
    # The host exports' one memcpy of the embedding into the caller's output.
    unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
    _ = len(values)


def _fit_out(a: UmapWordPtr, na: Int, first: Int) -> UmapFitOut:
    """The fitted outputs' four addresses after the operation's own `first`
    (core/neighbors_entry_table_umap.mojo), or none."""
    if na < first + 4:
        return UmapFitOut.none()
    return UmapFitOut(a[unsafe_offset=first], a[unsafe_offset=first + 1], a[unsafe_offset=first + 2], a[unsafe_offset=first + 3])


def umap_ops_host_run(operation: Int, a: UmapWordPtr, na: Int, p: UmapWordPtr, np: Int,
                      f: UmapFloatPtr) raises -> Int:
    # A negative row word names a metrics-store slot (the device column's slot form, lane vdf-scope-cluster7);
    # the CPU column has no store, and a member sends one only to a GPU image that published it.
    # THE DISPATCH ORDER (lane zero-cost-existing-1, 2026-11-28): the release's first test (the rows read) becomes
    # the range `>= UMAP_OP_ROWS_READ` (ids 3 .. 5; the layout check admitted only 0 .. 5), under which the rows
    # read is refused and the two new operations run. A released operation pays the release's compares in the
    # release's order (the range, the slot words, then FIT, FIT_EX, the transform's fall-through); only the graph
    # operations pay their own.
    if operation >= UMAP_OP_ROWS_READ:
        if operation == UMAP_OP_ROWS_READ or a[unsafe_offset=0] < 0:
            raise Error("umap ops: the CPU column reads host rows only (a store slot word was sent)")
        if operation == UMAP_OP_GRAPH:
            # `mojolearn.neighbors_graph` on the CPU column (lane sc-ann-1-umap)
            var gconfig = umap_graph_config(p, f)
            var gn = p[unsafe_offset=0]
            var gd = p[unsafe_offset=1]
            var gx = read_f32(a[unsafe_offset=0], gn * gd)
            return host_umap_neighbors_graph(gx, gn, gd, gconfig, a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], UmapFitOut(a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], 0))
        if operation >= UMAP_OP_FIT_KNN:
            # the fits from a supplied graph (lane sc-umap-graph-1, ids 6 and 7; the layout check admitted no
            # other id above 5). Their first address is the embedding's (never a slot word). The one compare
            # above is the only step `graph_`'s operation gains.
            if operation == UMAP_OP_FIT_DENS:
                # the fit with densmap or output_dens (lane w1008, id 8; a slot word for X was refused above)
                return _fit_dens_host(a, p, f)
            return _fit_supplied_host(operation, a, p, f)
        # UMAP_OP_FIT_GRAPH: `UMAP.graph_` read after a fit (lane sc-leftovers-1): the fit's graph body over the
        # fit's words.
        var fgconfig = umap_fit_graph_config(a, p, np, f)
        var fgn = p[unsafe_offset=0]
        var fgd = p[unsafe_offset=1]
        var fgkind = p[unsafe_offset=8]
        var fgdims = p[unsafe_offset=9]
        var fgx = read_f32(a[unsafe_offset=0], fgn * fgd)
        var fgtarget = List[Float32]()
        if fgkind != 0:
            fgtarget = read_f32(a[unsafe_offset=1], fgn * fgdims)
        # lane w530-t16: the nine-address form asks the graph's k-NN, sigmas and rhos too (one compare otherwise)
        var fgknn = UmapKnnOut(a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8]) if na == 9 else UmapKnnOut.none()
        fgknn.check_whole()  # lane w611a: asked, all four destinations named
        return host_umap_fit_graph(fgx, fgn, fgd, fgconfig, fgtarget, fgkind, fgdims, p[unsafe_offset=10], Float32(f[unsafe_offset=9]),
                                   UmapFitOut(a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], 0), fgknn)
    if a[unsafe_offset=0] < 0 or (operation == UMAP_OP_TRANSFORM and a[unsafe_offset=2] < 0):
        raise Error("umap ops: the CPU column reads host rows only (a store slot word was sent)")
    if operation == UMAP_OP_FIT:
        var config = umap_fit_config(p, np, f)
        var n = p[unsafe_offset=0]
        var d = p[unsafe_offset=1]
        var fo = _fit_out(a, na, 2)
        var x = read_f32(a[unsafe_offset=0], n * d)
        var output = f32_ptr(a[unsafe_offset=1])
        var embedding = host_umap_fit_transform(x, n, d, config, out_indptr=fo.indptr, out_indices=fo.indices,
                                                out_data=fo.data, out_ab=fo.ab)
        if len(embedding) != n * config.n_components:
            raise Error("UMAP returned an unexpected embedding shape")
        require_finite_f32(embedding, "UMAP returned a non-finite embedding")
        _store(output, embedding)
        return config.n_components
    if operation == UMAP_OP_FIT_EX:
        var config = umap_fit_ex_config(a, p, np, f)
        var fo = _fit_out(a, na, 4)
        var n = p[unsafe_offset=0]
        var d = p[unsafe_offset=1]
        var tkind = p[unsafe_offset=8]
        var tdims = p[unsafe_offset=9]
        var tk = p[unsafe_offset=10]
        var tw = Float32(f[unsafe_offset=9])
        var init_addr = a[unsafe_offset=2]
        var target_addr = a[unsafe_offset=3]
        var x = read_f32(a[unsafe_offset=0], n * d)
        var init = List[Float32]()
        if init_addr != 0:
            init = read_f32(init_addr, n * config.n_components)
            require_finite_f32(init, "UMAP initial embedding must be finite")
        var target = List[Float32]()
        if tkind != 0:
            target = read_f32(target_addr, n * tdims)
        var output = f32_ptr(a[unsafe_offset=1])
        var embedding = host_umap_fit_transform(x, n, d, config, init, target, tkind, tdims, tk, tw,
                                                fo.indptr, fo.indices, fo.data, fo.ab)
        if len(embedding) != n * config.n_components:
            raise Error("UMAP returned an unexpected embedding shape")
        require_finite_f32(embedding, "UMAP returned a non-finite embedding")
        _store(output, embedding)
        return config.n_components
    # UMAP_OP_TRANSFORM (the layout check refused any other id)
    var config = umap_transform_config(p, np, f)
    var n = p[unsafe_offset=0]
    var rows = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var training = read_f32(a[unsafe_offset=0], n * d)
    var fitted = read_f32(a[unsafe_offset=1], n * config.n_components)
    var queries = read_f32(a[unsafe_offset=2], rows * d)
    var output = f32_ptr(a[unsafe_offset=3])
    var embedding = host_umap_transform(training, fitted, queries, n, rows, d, config)
    if len(embedding) != rows * config.n_components:
        raise Error("UMAP transform returned an unexpected shape")
    require_finite_f32(embedding, "UMAP transform returned a non-finite embedding")
    _store(output, embedding)
    return config.n_components


def _fit_supplied_host(operation: Int, a: UmapWordPtr, p: UmapWordPtr, f: UmapFloatPtr) raises -> Int:
    """UMAP_OP_FIT_KNN / UMAP_OP_FIT_CONN on the CPU column: the device's `_fit_supplied_device` with the host
    bodies (umap/host/supplied_graph_host.mojo) and the host finiteness checks the fits make."""
    var config = umap_fit_supplied_config(a, p, f)
    var n = p[unsafe_offset=0]
    var tkind = p[unsafe_offset=8]
    var tdims = p[unsafe_offset=9]
    var nnz = p[unsafe_offset=12]
    var init = List[Float32]()
    if a[unsafe_offset=1] != 0:
        init = read_f32(a[unsafe_offset=1], n * config.n_components)
        require_finite_f32(init, "UMAP initial embedding must be finite")
    var fo = UmapFitOut(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9])
    var output = f32_ptr(a[unsafe_offset=0])
    var embedding: List[Float32]
    if operation == UMAP_OP_FIT_KNN:
        var target = List[Float32]()
        if tkind != 0:
            target = read_f32(a[unsafe_offset=2], n * tdims)
        embedding = host_umap_fit_from_knn_csr(a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], n, nnz, config, init, target, tkind, tdims, p[unsafe_offset=10],
                                               Float32(f[unsafe_offset=9]), fo)
    else:
        if tkind != 0:
            raise Error("ValueError: UMAP fitted from a connectivities graph takes no target y")
        embedding = host_umap_fit_from_connectivities(a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], n, nnz, config, init, fo)
    if len(embedding) != n * config.n_components:
        raise Error("UMAP returned an unexpected embedding shape")
    require_finite_f32(embedding, "UMAP returned a non-finite embedding")
    _store(output, embedding)
    return config.n_components


def _fit_dens_host(a: UmapWordPtr, p: UmapWordPtr, f: UmapFloatPtr) raises -> Int:
    """UMAP_OP_FIT_DENS on the CPU column (lane w1008): the device's `_fit_dens_device` with the host bodies
    (umap/host/densmap_host.mojo) and the host finiteness checks the fits make."""
    var config = umap_fit_dens_config(a, p, f)
    var dens = umap_fit_dens_words(a, p, f)
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var tkind = p[unsafe_offset=8]
    var tdims = p[unsafe_offset=9]
    var tk = p[unsafe_offset=10]
    var tw = Float32(f[unsafe_offset=9])
    var init = List[Float32]()
    if a[unsafe_offset=2] != 0:
        init = read_f32(a[unsafe_offset=2], n * config.n_components)
        require_finite_f32(init, "UMAP initial embedding must be finite")
    var target = List[Float32]()
    if tkind != 0:
        target = read_f32(a[unsafe_offset=3], n * tdims)
    var fo = UmapFitOut(a[unsafe_offset=10], a[unsafe_offset=11], a[unsafe_offset=12], a[unsafe_offset=4])
    var output = f32_ptr(a[unsafe_offset=1])
    var embedding: List[Float32]
    if a[unsafe_offset=7] != 0:
        embedding = host_densmap_fit_from_knn_csr(a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], n,
                                                  p[unsafe_offset=12], config, dens, init, target, tkind, tdims, tk,
                                                  tw, fo)
    elif a[unsafe_offset=0] != 0:
        var x = read_f32(a[unsafe_offset=0], n * d)
        embedding = host_densmap_fit_transform(x, n, d, config, dens, init, target, tkind, tdims, tk, tw, fo)
    else:
        raise Error("umap ops: a density fit reads X or a k-NN distance graph (neither was sent)")
    if len(embedding) != n * config.n_components:
        raise Error("UMAP returned an unexpected embedding shape")
    require_finite_f32(embedding, "UMAP returned a non-finite embedding")
    if dens.rad_emb != 0:
        host_densmap_embedding_radii(embedding, n, config.n_components, config.n_neighbors, dens.rad_emb)
    _store(output, embedding)
    return config.n_components


def umap_ops_host_words(operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """The binding exports' path: the same layout check and body as the
    table entry, over the words they unpacked."""
    umap_ops_check_layout(operation, len(addresses), len(ints), len(floats))
    var a = UmapWordPtr(unsafe_from_address=Int(addresses.unsafe_ptr()))
    var p = UmapWordPtr(unsafe_from_address=Int(ints.unsafe_ptr()))
    var f = UmapFloatPtr(unsafe_from_address=Int(floats.unsafe_ptr()))
    var columns = umap_ops_host_run(operation, a, len(addresses), p, len(ints), f)
    _ = addresses
    _ = ints
    _ = floats
    return columns


def umap_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        umap_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = UmapWordPtr(unsafe_from_address=aa)
        var p = UmapWordPtr(unsafe_from_address=pp)
        var f = UmapFloatPtr(unsafe_from_address=ff)
        var r = UmapWordPtr(unsafe_from_address=result)
        r[] = umap_ops_host_run(operation, a, na, p, np, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct UmapOpsHostAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(umap_ops_host_v1)


comptime _OPS_SLOT = "MojolearnUmapOpsHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnUmapOpsHostFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime UMAP_OPS_HOST_API = SharedSlot[UmapOpsHostAPI, _OPS_SLOT]
