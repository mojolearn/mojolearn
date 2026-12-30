# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUESTS OF THE CHECK checks/native_tests/ivf_ops_table.mojo, one typed call (ivf/ivf_entry_table.mojo) of an
IVF-Flat CPU entry each. No `main()` and no `test_*` here: a helper module, never a check
file of its own. It was ivf/ivf_query_run.mojo, the typed RUN of the deleted Python package's IVF doors; the product
calls the entry through its typed calls (cluster/ann_member_form.mojo), so the module moved here
(lane w773; docs/TOMBSTONES.md NEIGHBORS_DOOR_ROUTE). No arithmetic lives here; the bodies are the entries'.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from ivf.ivf_entry_table import (
    IvfIndexSpans, IvfIndexWords, ivf_build_call, ivf_extend_call,
    ivf_index_export_call, ivf_index_prepare_call, ivf_index_release_call, ivf_index_search_call,
    ivf_search_call,
)

#: "No resident handle" (both registries mint handles from 1).
comptime IVF_NO_HANDLE = -1


@fieldwise_init
struct IvfBuildRequest(Copyable, Movable):
    """`IVFIndex.fit`: the rows at `x` and the five output buffers."""
    var x: Int
    var spans: IvfIndexSpans
    var index: IvfIndexWords
    var iters: Int
    var seed: Int


def ivf_build_run(entry: NativeDescriptorCall, request: IvfBuildRequest) raises -> Int:
    """The CPU build: all five arrays are written, and no handle is minted (`IVF_NO_HANDLE`)."""
    ivf_build_call(entry, request.x, request.spans, request.index.n, request.index.dim, request.index.n_lists,
                   request.iters, request.index.metric, request.seed)
    return IVF_NO_HANDLE


@fieldwise_init
struct IvfSearchRequest(Copyable, Movable):
    """One search. `handle` names a resident index, or `IVF_NO_HANDLE`: the
    five arrays at `spans` are read and admitted by this call. `keep` is the
    sample filter's address (0: none; never with partial storage)."""
    var index: IvfIndexWords
    var handle: Int
    var spans: IvfIndexSpans
    var queries: Int
    var distances: Int
    var ids: Int
    var candidates: Int
    var keep: Int
    var m: Int
    var k: Int
    var n_probes: Int
    var partial: Bool


def ivf_search_run(entry: NativeDescriptorCall, request: IvfSearchRequest) raises:
    if request.handle != IVF_NO_HANDLE:
        ivf_index_search_call(entry, request.handle, request.queries, request.distances, request.ids,
                              request.candidates, request.keep, request.index, request.m, request.k,
                              request.n_probes, request.partial)
        return
    ivf_search_call(entry, request.spans, request.queries, request.distances, request.ids, request.candidates,
                    request.keep, request.index, request.m, request.k, request.n_probes, request.partial)


def ivf_prepare_run(entry: NativeDescriptorCall, spans: IvfIndexSpans, index: IvfIndexWords,
                    partial: Bool) raises -> Int:
    """Admit the five arrays once and keep them prepared: the handle."""
    return ivf_index_prepare_call(entry, spans, index, partial)


def ivf_release_run(entry: NativeDescriptorCall, handle: Int) raises:
    ivf_index_release_call(entry, handle)


def ivf_export_run(entry: NativeDescriptorCall, handle: Int, list_data: Int, count: Int) raises:
    """The device index's list vectors written to `count` float32 words."""
    ivf_index_export_call(entry, handle, list_data, count)


@fieldwise_init
struct IvfExtendRequest(Copyable, Movable):
    """`IVFIndex.extend`: the built index, the new rows and the four output
    buffers (the centres and their norms do not change)."""
    var index: IvfIndexWords
    var spans: IvfIndexSpans
    var new_x: Int
    var n_new: Int
    var offsets_out: Int
    var indices_out: Int
    var list_data_out: Int
    var labels_out: Int


def ivf_extend_run(entry: NativeDescriptorCall, request: IvfExtendRequest) raises:
    ivf_extend_call(entry, request.spans, request.new_x, request.offsets_out, request.indices_out,
                    request.list_data_out, request.labels_out, request.index, request.n_new)
