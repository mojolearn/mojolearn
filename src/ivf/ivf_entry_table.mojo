# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The IVF-Flat entry's operations, request layouts and typed calls: one
`NativeDescriptorCall` per column (ivf/ops_entry_device.mojo,
ivf/ops_entry_host_build.mojo), dispatching on its operation id; the route
rows (cluster/member_route_rows_p3nbr.mojo) name it and IVFIndex's member
(cluster/ann_member_form.mojo) calls it through the typed calls below.

Request layouts (a: addresses, p: Int words; no float word), with
the optional sample filter as a fixed last address (0: none).
  IVF_OP_BUILD           a [x, centers, center_norms, offsets, indices, list_data]
                         p [n, dim, n_lists, kmeans_n_iters, metric, seed]            -> 0
  IVF_OP_BUILD_RESIDENT  a [x, centers, center_norms, offsets, indices]
                         p [n, dim, n_lists, kmeans_n_iters, metric, seed]            -> handle
  IVF_OP_SEARCH          a [centers, center_norms, offsets, indices, list_data, queries,
                            distances, ids, candidates, filter (0: none)]
                         p [n, dim, n_lists, metric, m, k, n_probes]                  -> 0
  IVF_OP_INDEX_PREPARE   a [centers, center_norms, offsets, indices, list_data]
                         p [n, dim, n_lists, metric]                                  -> handle
  IVF_OP_INDEX_SEARCH    a [queries, distances, ids, candidates, filter (0: none)]
                         p [handle, n, dim, n_lists, metric, m, k, n_probes]          -> 0
  IVF_OP_INDEX_RELEASE   a []  p [handle]                                             -> 0
  IVF_OP_INDEX_EXPORT    a [list_data]  p [handle, count]                             -> 0
  IVF_OP_EXTEND          a [centers, center_norms, offsets, indices, list_data, new_x,
                            offsets_out, indices_out, list_data_out, labels_out]
                         p [n, dim, n_lists, metric, n_new]                           -> 0
AN INDEX OVER SEVERAL DEVICES (bodies ivf/parts_device.mojo; the driver binds each call's device to its thread):
  IVF_OP_PARTS_ADMIT     a [centers, center_norms, offsets, indices]
                         p [n, dim, n_lists, metric]                                  -> 0
  IVF_OP_PART_PREPARE    a [centers, center_norms, offsets, indices, list_data] (all 0 with a source)
                         p [source handle (0: none), n, dim, n_lists, metric, parts, part] -> the part's handle
                         (the WHOLE index's words; IVF_OP_INDEX_RELEASE releases a part)
  IVF_OP_PARTS_ROOM      a []  p [parts, m, k]                                        -> room
  IVF_OP_PART_SEARCH     a [queries]
                         p [handle, room, part, n, dim, n_lists, metric, n_probes]    -> the answer's words that passed
                         through host memory (the PART's words)
  IVF_OP_PARTS_MERGE     a [distances, ids, candidates]  p [room, metric]             -> 0
  IVF_OP_PARTS_ROOM_FREE a []  p [room]                                               -> 0
The CPU column answers all but IVF_OP_BUILD_RESIDENT, IVF_OP_INDEX_EXPORT and the operations over several devices (its
prepared index keeps the caller's arrays; nothing lives on a device, and it has one device); the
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
comptime IVF_OP_PARTS_ADMIT = 8
comptime IVF_OP_PART_PREPARE = 9
comptime IVF_OP_PARTS_ROOM = 10
comptime IVF_OP_PART_SEARCH = 11
comptime IVF_OP_PARTS_MERGE = 12
comptime IVF_OP_PARTS_ROOM_FREE = 13
comptime IVF_OPERATION_COUNT = 14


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
        want_p = 7
    elif operation == IVF_OP_INDEX_PREPARE:
        want_a = 5
        want_p = 4
    elif operation == IVF_OP_INDEX_SEARCH:
        want_a = 5
        want_p = 8
    elif operation == IVF_OP_INDEX_RELEASE:
        want_a = 0
        want_p = 1
    elif operation == IVF_OP_INDEX_EXPORT:
        want_a = 1
        want_p = 2
    elif operation == IVF_OP_EXTEND:
        want_a = 10
        want_p = 5
    elif operation == IVF_OP_PARTS_ADMIT:
        want_a = 4
        want_p = 4
    elif operation == IVF_OP_PART_PREPARE:
        want_a = 5
        want_p = 7
    elif operation == IVF_OP_PARTS_ROOM:
        want_a = 0
        want_p = 3
    elif operation == IVF_OP_PART_SEARCH:
        want_a = 1
        want_p = 8
    elif operation == IVF_OP_PARTS_MERGE:
        want_a = 3
        want_p = 2
    elif operation == IVF_OP_PARTS_ROOM_FREE:
        want_a = 0
        want_p = 1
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
                    candidates: Int, keep: Int, index: IvfIndexWords, m: Int, k: Int, n_probes: Int) raises:
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data,
                                queries, distances, ids, candidates, keep]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric, m, k, n_probes]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_SEARCH, addresses, ints, floats)


def ivf_index_prepare_call(entry: NativeDescriptorCall, spans: IvfIndexSpans, index: IvfIndexWords) raises -> Int:
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric]
    var floats = List[Float64]()
    return native_descriptor_call(entry, IVF_OP_INDEX_PREPARE, addresses, ints, floats)


def ivf_index_search_call(entry: NativeDescriptorCall, handle: Int, queries: Int, distances: Int, ids: Int,
                          candidates: Int, keep: Int, index: IvfIndexWords, m: Int, k: Int, n_probes: Int) raises:
    var addresses: List[Int] = [queries, distances, ids, candidates, keep]
    var ints: List[Int] = [handle, index.n, index.dim, index.n_lists, index.metric, m, k, n_probes]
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


# an index over several devices: the calling thread's bound device is the one each call works on


@always_inline
def ivf_part_start(part: Int, rows: Int, parts: Int) -> Int:
    """THE CUT: part `part`'s first stored row (part `part + 1`'s start is its end): contiguous, balanced to one row. The
    driver and the entry read this one body."""
    return part * rows // parts


def ivf_parts_admit_call(entry: NativeDescriptorCall, spans: IvfIndexSpans, index: IvfIndexWords) raises:
    """An index in host memory admitted on the merging device, once before its parts are made."""
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_PARTS_ADMIT, addresses, ints, floats)


def ivf_part_prepare_call(entry: NativeDescriptorCall, source: Int, spans: IvfIndexSpans, index: IvfIndexWords,
                          parts: Int, part: Int) raises -> Int:
    """Part `part` of `parts` on this device, from the resident index `source` or (0) from the host arrays; its handle."""
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data]
    var ints: List[Int] = [source, index.n, index.dim, index.n_lists, index.metric, parts, part]
    var floats = List[Float64]()
    return native_descriptor_call(entry, IVF_OP_PART_PREPARE, addresses, ints, floats)


def ivf_parts_room_call(entry: NativeDescriptorCall, parts: Int, m: Int, k: Int) raises -> Int:
    """The room of one search, on the merging device."""
    var addresses = List[Int]()
    var ints: List[Int] = [parts, m, k]
    var floats = List[Float64]()
    return native_descriptor_call(entry, IVF_OP_PARTS_ROOM, addresses, ints, floats)


def ivf_part_search_call(entry: NativeDescriptorCall, handle: Int, room: Int, part: Int, queries: Int,
                         index: IvfIndexWords, n_probes: Int) raises -> Int:
    """The part's search, its answer into the room; the words of it that passed through host memory. `index`: the
    PART's words (its rows)."""
    var addresses: List[Int] = [queries]
    var ints: List[Int] = [handle, room, part, index.n, index.dim, index.n_lists, index.metric, n_probes]
    var floats = List[Float64]()
    return native_descriptor_call(entry, IVF_OP_PART_SEARCH, addresses, ints, floats)


def ivf_parts_merge_call(entry: NativeDescriptorCall, room: Int, metric: Int, distances: Int, ids: Int,
                         candidates: Int) raises:
    """The room's answers merged on the merging device into the caller's arrays."""
    var addresses: List[Int] = [distances, ids, candidates]
    var ints: List[Int] = [room, metric]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_PARTS_MERGE, addresses, ints, floats)


def ivf_parts_room_free_call(entry: NativeDescriptorCall, room: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [room]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_PARTS_ROOM_FREE, addresses, ints, floats)


def ivf_extend_call(entry: NativeDescriptorCall, spans: IvfIndexSpans, new_x: Int, offsets_out: Int,
                    indices_out: Int, list_data_out: Int, labels_out: Int, index: IvfIndexWords,
                    n_new: Int) raises:
    var addresses: List[Int] = [spans.centers, spans.center_norms, spans.offsets, spans.indices, spans.list_data,
                                new_x, offsets_out, indices_out, list_data_out, labels_out]
    var ints: List[Int] = [index.n, index.dim, index.n_lists, index.metric, n_new]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, IVF_OP_EXTEND, addresses, ints, floats)
