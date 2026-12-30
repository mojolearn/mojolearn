# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The IVF-Flat entry's operations, request layouts and typed calls: one
`NativeDescriptorCall` per column (ivf/ops_entry_device.mojo,
ivf/ops_entry_host_build.mojo), dispatching on its operation id; the route
rows (cluster/member_route_rows_p3nbr.mojo) name it and IVFIndex's member
(cluster/ann_member_form.mojo) calls it through the typed calls below.

Request layouts (a: addresses, p: Int words; no float word), with
the optional sample filter as a fixed last address (0: none) and the
partial-storage flag as a fixed last word.
  IVF_OP_BUILD           a [x, centers, center_norms, offsets, indices, list_data]
                         p [n, dim, n_lists, kmeans_n_iters, metric, seed]            -> 0
  IVF_OP_BUILD_RESIDENT  a [x, centers, center_norms, offsets, indices]
                         p [n, dim, n_lists, kmeans_n_iters, metric, seed]            -> handle
  IVF_OP_SEARCH          a [centers, center_norms, offsets, indices, list_data, queries,
                            distances, ids, candidates, filter (0: none)]
                         p [n, dim, n_lists, metric, m, k, n_probes, partial]         -> 0
  IVF_OP_INDEX_PREPARE   a [centers, center_norms, offsets, indices, list_data]
                         p [n, dim, n_lists, metric, partial]                         -> handle
  IVF_OP_INDEX_SEARCH    a [queries, distances, ids, candidates, filter (0: none)]
                         p [handle, n, dim, n_lists, metric, m, k, n_probes, partial] -> 0
  IVF_OP_INDEX_RELEASE   a []  p [handle]                                             -> 0
  IVF_OP_INDEX_EXPORT    a [list_data]  p [handle, count]                             -> 0
  IVF_OP_EXTEND          a [centers, center_norms, offsets, indices, list_data, new_x,
                            offsets_out, indices_out, list_data_out, labels_out]
                         p [n, dim, n_lists, metric, n_new]                           -> 0
The CPU column answers all but IVF_OP_BUILD_RESIDENT and IVF_OP_INDEX_EXPORT (its
prepared index keeps the caller's arrays; nothing lives on a device); the
search-only entry (ivf/ops_entry_host.mojo) also refuses IVF_OP_BUILD.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call

comptime IVF_OP_BUILD = 0
comptime IVF_OP_BUILD_RESIDENT = 1
comptime IVF_OP_SEARCH = 2
comptime IVF_OP_INDEX_PREPARE = 3
comptime IVF_OP_INDEX_SEARCH = 4
comptime IVF_OP_INDEX_RELEASE = 5
comptime IVF_OP_INDEX_EXPORT = 6
comptime IVF_OP_EXTEND = 7
comptime IVF_OPERATION_COUNT = 8


def ivf_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if not result:
        raise Error("ivf ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or na < 0 or np < 0 or nf != 0:
        raise Error("ivf ops: null or invalid request span")
    var want_a: Int
    var want_p: Int
    if operation == IVF_OP_BUILD:
        want_a = 6
        want_p = 6
    elif operation == IVF_OP_BUILD_RESIDENT:
        want_a = 5
        want_p = 6
    elif operation == IVF_OP_SEARCH:
        want_a = 10
        want_p = 8
    elif operation == IVF_OP_INDEX_PREPARE:
        want_a = 5
        want_p = 5
    elif operation == IVF_OP_INDEX_SEARCH:
        want_a = 5
        want_p = 9
    elif operation == IVF_OP_INDEX_RELEASE:
        want_a = 0
        want_p = 1
    elif operation == IVF_OP_INDEX_EXPORT:
        want_a = 1
        want_p = 2
    elif operation == IVF_OP_EXTEND:
        want_a = 10
        want_p = 5
    else:
        raise Error("ivf ops: unknown operation " + String(operation))
    if na != want_a or np != want_p:
        raise Error("ivf ops: request spans differ from operation " + String(operation))


# ---------------------------------------------------------------- typed calls
# Each call is synchronous; the caller keeps every addressed buffer alive
# until it returns.


@fieldwise_init
struct IvfIndexWords(Copyable, Movable):
    """The four words that name a built index: rows, features, lists and
    the metric code."""
    var n: Int
    var dim: Int
    var n_lists: Int
    var metric: Int


@fieldwise_init
struct IvfIndexSpans(Copyable, Movable):
    """The addresses of a built index's five arrays (the build's outputs)."""
    var centers: Int
    var center_norms: Int
    var offsets: Int
    var indices: Int
    var list_data: Int


def ivf_build_call(entry: NativeDescriptorCall, x: Int, spans: IvfIndexSpans, n: Int, dim: Int, n_lists: Int,
                   iters: Int, metric: Int, seed: Int) raises:
    var addresses: List[Int] = [x, spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data]
    var ints: List[Int] = [n, dim, n_lists, iters, metric, seed]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_BUILD, addresses, ints, floats)


def ivf_build_resident_call(entry: NativeDescriptorCall, x: Int, spans: IvfIndexSpans, n: Int, dim: Int,
                            n_lists: Int, iters: Int, metric: Int, seed: Int) raises -> Int:
    """The resident build: the four small arrays written (`spans.list_data`
    is unread: the vectors stay on the device); the handle."""
    var addresses: List[Int] = [x, spans.centers, spans.center_norms, spans.offsets, spans.indices]
    var ints: List[Int] = [n, dim, n_lists, iters, metric, seed]
    var floats = List[Float64]()
    return native_descriptor_call(entry, IVF_OP_BUILD_RESIDENT, addresses, ints, floats)


def ivf_search_call(entry: NativeDescriptorCall, spans: IvfIndexSpans, queries: Int, distances: Int, ids: Int,
                    candidates: Int, keep: Int, index: IvfIndexWords, m: Int, k: Int, n_probes: Int,
                    partial: Bool) raises:
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data,
                                queries, distances, ids, candidates, keep]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric, m, k, n_probes, Int(partial)]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_SEARCH, addresses, ints, floats)


def ivf_index_prepare_call(entry: NativeDescriptorCall, spans: IvfIndexSpans, index: IvfIndexWords,
                           partial: Bool) raises -> Int:
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric, Int(partial)]
    var floats = List[Float64]()
    return native_descriptor_call(entry, IVF_OP_INDEX_PREPARE, addresses, ints, floats)


def ivf_index_search_call(entry: NativeDescriptorCall, handle: Int, queries: Int, distances: Int, ids: Int,
                          candidates: Int, keep: Int, index: IvfIndexWords, m: Int, k: Int, n_probes: Int,
                          partial: Bool) raises:
    var addresses: List[Int] = [queries, distances, ids, candidates, keep]
    var ints: List[Int] = [handle, index.n, index.dim, index.n_lists, index.metric, m, k, n_probes, Int(partial)]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_INDEX_SEARCH, addresses, ints, floats)


def ivf_index_release_call(entry: NativeDescriptorCall, handle: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [handle]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_INDEX_RELEASE, addresses, ints, floats)


def ivf_index_export_call(entry: NativeDescriptorCall, handle: Int, list_data: Int, count: Int) raises:
    var addresses: List[Int] = [list_data]
    var ints: List[Int] = [handle, count]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_INDEX_EXPORT, addresses, ints, floats)


def ivf_extend_call(entry: NativeDescriptorCall, spans: IvfIndexSpans, new_x: Int, offsets_out: Int,
                    indices_out: Int, list_data_out: Int, labels_out: Int, index: IvfIndexWords,
                    n_new: Int) raises:
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data,
                                new_x, offsets_out, indices_out, list_data_out, labels_out]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric, n_new]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_EXTEND, addresses, ints, floats)
