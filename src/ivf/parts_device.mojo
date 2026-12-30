# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IVF-FLAT INDEX OVER SEVERAL DEVICES, ON THE DEVICES (lane w1139): the bodies of the operations IVF_OP_PARTS_* and
IVF_OP_PART_* of ivf/ivf_entry_table.mojo. `IVFIndex(devices=...)`'s driver (parallel/parallel_devices_kept.mojo THE IVF
PARTS) names the devices and the order of the calls; every row, word and candidate moves here, by kernels and copies.

THE CUT. Part p of P holds the stored rows [p n // P, (p + 1) n // P): a contiguous cut of the index's lists, so inside
a part every list still ascends by original id. Each part is a resident index of its own rows (ivf/resident.mojo) with
the whole index's centroids, its own clipped list offsets, and the ORIGINAL ids of its rows, so a part's search answers
in the whole index's ids and nothing is mapped back afterwards. An index that lies on a device is cut device to device;
one that lies in host memory (loaded or extended) is admitted once on the merging device, then each part's rows go
straight to the part's device.

THE SEARCH. Every part takes the whole search's queries, probes the same lists (the centroids are the same words) and
leaves its k best with their SQUARED distances on its device; it copies them into its place in the ROOM, memory of the
merging device. The merge orders all the parts' candidates of a query, takes the root where the metric has one, and
writes the caller's arrays: the one download of a search.

THE ONE ORDER (`identical`, every vendor and the CPU library, which has one device and searches the whole index): a
query's answer is its candidates ascending by (squared distance, original id), the first k. A candidate's distance is one
chain over its own row's features, whichever part holds the row, and original ids are distinct, so the order is total and
the answer is the one-device answer bit for bit, for any number of parts and in any order of their arrival. The root is
taken after the order is fixed, one word at a time, as on one device.

DEVICES AND LOCKS. Each entry holds the device-work record of its calling thread's device (ivf/ops_entry_device.mojo).
Another device's memory is reached through the context kept for the pair (that record, the other device)
(core/driver_device_ctx.mojo), which no other thread uses meanwhile; a view of it is made, never a second owner. The
room is made and freed on the merging device. A copy between two devices is core/multi_gpu.mojo `transfer_bytes`: device
to device, staged through pinned memory between two AMD devices only (its note).

COST. Per fit and device list: the admission (an index in host memory only) and one preparation a part. Per search: one
upload of the queries a part, the part's search, three copies a part, one merge launch of parts x m x k threads (each
log2 k steps a part), one launch over the queries, one root launch, one download."""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.driver_device_ctx import driver_process_ctx
from core.hostptr import f32_ptr, i32_ptr, read_f32, u32_ptr
from core.launch_words import launch_tid
from core.multi_gpu import transfer_bytes
from core.neural_context import process_ctx
from core.segmented_sort import float_to_sortable
from ivf.impl.neighbors.ivf_common import (
    IVF_OUT_OF_BOUNDS_RECORD, ivf_out_of_bounds_distance, postprocess_distances_is_identity,
)
from ivf.impl.neighbors.ivf_flat.ivf_finite_device import ivf_device_first_over_bound
from ivf.impl.neighbors.ivf_flat.ivf_flat_build import IvfFlatBuildDevice, upload_f32_addr
from ivf.impl.neighbors.ivf_flat.ivf_flat_index import IvfFlatIndex, IvfFlatSearchParams, ivf_validate_data
from ivf.impl.neighbors.ivf_flat.ivf_flat_search import ivf_flat_search_cells, ivf_sqrt_device
from ivf.ivf_entry_table import ivf_part_start
from ivf.ivf_index_arrays_run import ivf_arrays_check_cells, ivf_index_extent_words, ivf_search_extent_words
from ivf.resident import (
    IVF_DEVCTX_SLOT, ivf_resident_check, ivf_resident_lease, ivf_resident_register_built, ivf_room_close,
    ivf_room_lease, ivf_room_open,
)

comptime _TPB = 256
comptime _F32 = MutPointer[Float32, MutAnyOrigin]
comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]
#: cells one finiteness scan indexes (its flat index is an int32)
comptime _SCAN_CELLS = 1 << 30


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB


# ---------------------------------------------------------------- the admission of an index in host memory


def _offsets_kernel(off: _I32, n_lists_in: Int32, n_in: Int32, flags: _I32):
    """flags[0] = 1 when the list offsets are not 0 .. n, nondecreasing."""
    var l = launch_tid()
    var n_lists = Int(n_lists_in)
    if l > n_lists:
        return
    var here = off.unsafe_load(l)
    if l == 0 and here != 0:
        flags.unsafe_store(0, Int32(1))
    if l == n_lists:
        if here != n_in:
            flags.unsafe_store(0, Int32(1))
    elif here > off.unsafe_load(l + 1):
        flags.unsafe_store(0, Int32(1))


def _ids_held_kernel(ind: _U32, n_in: Int32, held: _I32, flags: _I32):
    """held[v] += 1 for the id v of each stored row; an id outside [0, n) sets flags[1]."""
    var s = launch_tid()
    if s >= Int(n_in):
        return
    var v = ind.unsafe_load(s)
    if v >= UInt32(n_in):
        flags.unsafe_store(1, Int32(1))
        return
    _ = Atomic.fetch_add(held.unsafe_offset(Int(v)), Int32(1))


def _ids_once_kernel(held: _I32, n_in: Int32, flags: _I32):
    """flags[1] = 1 when an id is held by other than exactly one row."""
    var v = launch_tid()
    if v < Int(n_in) and held.unsafe_load(v) != 1:
        flags.unsafe_store(1, Int32(1))


def _ids_ascend_kernel(ind: _U32, n_in: Int32, starts: _I32, flags: _I32):
    """flags[2] = 1 when a row's id is not above the id stored before it in the same list; starts[s] = 1 where a list
    starts at row s (`_list_starts_kernel`)."""
    var s = launch_tid()
    if s >= 1 and s < Int(n_in) and starts.unsafe_load(s) == 0:
        if ind.unsafe_load(s - 1) >= ind.unsafe_load(s):
            flags.unsafe_store(2, Int32(1))


def _list_starts_kernel(off: _I32, n_lists_in: Int32, n_in: Int32, starts: _I32):
    """starts[off[l]] = 1 for every list l whose first row is a stored one."""
    var l = launch_tid()
    if l < Int(n_lists_in):
        var s = off.unsafe_load(l)
        if s < n_in:
            starts.unsafe_store(Int(s), Int32(1))


def _first_over_bound(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], cells: Int) raises -> Int:
    """The first of `cells` words of `buf` that is not finite or has magnitude at or above 2^63, or -1."""
    var at = 0
    while at < cells:  # driver-loop: over the scan's int32-indexed stretches (one below 2^30 cells)
        var width = min(cells - at, _SCAN_CELLS)
        var stretch = buf.create_sub_buffer[DType.float32](at, width)
        var found = ivf_device_first_over_bound(ctx, stretch, width)
        _ = stretch^
        if found >= 0:
            return at + found
        at += width
    return -1


def _admit_values(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], cells: Int, first: Int, what: String) raises:
    """`ivf_validate_data`'s refusal over words already on the device; `first` is the place of the first of them in the
    whole array `what` names."""
    var found = _first_over_bound(ctx, buf, cells)
    if found >= 0:
        raise Error(
            "ivf_flat: " + what + " value at flat position " + String(first + found)
            + " is not finite or has magnitude at or above 2^63; remove or impute it first."
        )


def _flags_of(ctx: DeviceContext, mut flags: DeviceBuffer[DType.int32]) raises -> List[Int32]:
    var found = List[Int32](length=3, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=found.unsafe_ptr(), src_buf=flags)
    ctx.synchronize()
    return found^


def ivf_parts_admit_run(
    centers: Int, center_norms: Int, offsets: Int, indices: Int, n: Int, dim: Int, n_lists: Int, metric: Int,
) raises:
    """An index in host memory, admitted before it is cut: what `ivf_validate_index_arrays` refuses, on the device (the
    centroids' values, the list offsets, the ids a permutation of the rows ascending in every list). The stored vectors
    are tested where they go (`ivf_part_prepare_run`)."""
    ivf_index_extent_words(n, dim, n_lists)
    if n < 1 or dim < 1 or n_lists < 1:
        raise Error("ivf_flat index: n_lists, dim and n_rows must all be at least 1, got n_lists=" + String(n_lists)
                    + " dim=" + String(dim) + " n_rows=" + String(n))
    if n < n_lists:
        raise Error("ivf_flat index: number of rows (" + String(n) + ") can't be less than n_lists (" + String(n_lists) + ")")
    _ = postprocess_distances_is_identity(metric)  # refuses a metric code this index does not carry
    var ctx = process_ctx[IVF_DEVCTX_SLOT]()
    var dcenters = upload_f32_addr(ctx, centers, n_lists * dim)
    _admit_values(ctx, dcenters, n_lists * dim, 0, String("index centers"))
    _ = dcenters^
    var dnorms = upload_f32_addr(ctx, center_norms, n_lists)
    _admit_values(ctx, dnorms, n_lists, 0, String("index center norms"))
    _ = dnorms^
    var off = ctx.enqueue_create_buffer[DType.int32](n_lists + 1)
    ctx.enqueue_copy(dst_buf=off, src_ptr=i32_ptr(offsets))
    var flags = ctx.enqueue_create_buffer[DType.int32](3)
    ctx.enqueue_memset(flags, Int32(0))
    ctx.enqueue_function[_offsets_kernel](
        off.unsafe_ptr(), Int32(n_lists), Int32(n), flags.unsafe_ptr(),
        grid_dim=_blocks(n_lists + 1), block_dim=_TPB,
    )
    # the offsets first: the kernels below store at the places they name
    if _flags_of(ctx, flags)[0] != 0:
        raise Error("ivf_flat index: list offsets must run from 0 to n_rows = " + String(n)
                    + " and never decrease; the index is damaged: rebuild it")
    var ind = ctx.enqueue_create_buffer[DType.uint32](n)
    ctx.enqueue_copy(dst_buf=ind, src_ptr=u32_ptr(indices))
    var held = ctx.enqueue_create_buffer[DType.int32](n)
    var starts = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(held, Int32(0))
    ctx.enqueue_memset(starts, Int32(0))
    ctx.enqueue_function[_ids_held_kernel](
        ind.unsafe_ptr(), Int32(n), held.unsafe_ptr(), flags.unsafe_ptr(), grid_dim=_blocks(n), block_dim=_TPB,
    )
    ctx.enqueue_function[_ids_once_kernel](
        held.unsafe_ptr(), Int32(n), flags.unsafe_ptr(), grid_dim=_blocks(n), block_dim=_TPB,
    )
    ctx.enqueue_function[_list_starts_kernel](
        off.unsafe_ptr(), Int32(n_lists), Int32(n), starts.unsafe_ptr(), grid_dim=_blocks(n_lists), block_dim=_TPB,
    )
    ctx.enqueue_function[_ids_ascend_kernel](
        ind.unsafe_ptr(), Int32(n), starts.unsafe_ptr(), flags.unsafe_ptr(), grid_dim=_blocks(n), block_dim=_TPB,
    )
    var found = _flags_of(ctx, flags)
    _ = off^
    _ = ind^
    _ = held^
    _ = starts^
    _ = flags^
    if found[1] != 0:
        raise Error("ivf_flat index: the carried row ids must be a permutation of 0 .. n_rows - 1; the index is damaged:"
                    + " rebuild it")
    if found[2] != 0:
        raise Error("ivf_flat index: a list does not carry its ids ascending; the index is damaged: rebuild it")


# ---------------------------------------------------------------- a part and its device


def _part_offsets_kernel(off: _I32, words_in: Int32, first_in: Int32, rows_in: Int32):
    """off[l] = the whole index's offset clipped to the part's rows [first, first + rows), counted from its first."""
    var l = launch_tid()
    if l < Int(words_in):
        var o = off.unsafe_load(l) - first_in
        off.unsafe_store(l, Int32(0) if o < 0 else (rows_in if o > rows_in else o))


def _brought[D: DType](
    src_ctx: DeviceContext, ctx: DeviceContext, mut src: DeviceBuffer[D], first: Int, count: Int, cross: Bool
) raises -> DeviceBuffer[D]:
    """`count` words of `src` from word `first`, in a new buffer of `ctx`; complete on return. `src_ctx`: the context the
    calling thread's record has on the source's device; the source's own buffer is only read."""
    var made = ctx.enqueue_create_buffer[D](count)
    ctx.synchronize()
    var view = DeviceBuffer[D](
        src_ctx, src.unsafe_ptr().unsafe_offset(first).unsafe_origin_cast[MutAnyOrigin](), count, owning=False)
    transfer_bytes[D](src_ctx, ctx, view, made, count, cross)
    ctx.synchronize()
    _ = view^
    return made^


def ivf_part_prepare_run(
    source: Int, centers: Int, center_norms: Int, offsets: Int, indices: Int, list_data: Int,
    n: Int, dim: Int, n_lists: Int, metric: Int, parts: Int, part: Int,
) raises -> Int:
    """Part `part` of `parts` of an index, made on the calling thread's device; the part's handle. `source` is the
    resident index the rows come from, device to device (the five addresses are then unread), or 0: the five arrays lie
    in host memory, admitted by `ivf_parts_admit_run`, and the part's stored vectors are tested here."""
    ivf_index_extent_words(n, dim, n_lists)
    if parts < 1 or parts > n or part < 0 or part >= parts:
        raise Error("ivf_flat: part " + String(part) + " of " + String(parts) + " over " + String(n) + " stored rows")
    var first = ivf_part_start(part, n, parts)
    var rows = ivf_part_start(part + 1, n, parts) - first
    var ctx = process_ctx[IVF_DEVCTX_SLOT]()
    var built = IvfFlatBuildDevice(ctx)
    if source != 0:
        ivf_resident_check(source, n, dim, n_lists, metric)
        var lease = ivf_resident_lease(source)
        ref whole = lease[]
        var src_ctx = driver_process_ctx[IVF_DEVCTX_SLOT](whole.device)
        var cross = whole.device != Int(ctx.id())
        built.dcenters = _brought(src_ctx, ctx, whole.dev.dcenters, 0, n_lists * dim, cross)
        built.dcenter_norm = _brought(src_ctx, ctx, whole.dev.dcenter_norm, 0, n_lists, cross)
        built.dlist_data = _brought(src_ctx, ctx, whole.dev.dlist_data, first * dim, rows * dim, cross)
        built.d_off = _brought(src_ctx, ctx, whole.dev.d_off, 0, n_lists + 1, cross)
        built.d_ind = _brought(src_ctx, ctx, whole.dev.d_ind, first, rows, cross)
        _ = lease^  # the whole index's buffers live through the copies
    else:
        built.dcenters = upload_f32_addr(ctx, centers, n_lists * dim)
        built.dcenter_norm = upload_f32_addr(ctx, center_norms, n_lists)
        built.dlist_data = upload_f32_addr(ctx, list_data + 4 * first * dim, rows * dim)
        _admit_values(ctx, built.dlist_data, rows * dim, first * dim, String("index list data"))
        built.d_off = ctx.enqueue_create_buffer[DType.int32](n_lists + 1)
        built.d_ind = ctx.enqueue_create_buffer[DType.uint32](rows)
        ctx.enqueue_copy(dst_buf=built.d_off, src_ptr=i32_ptr(offsets))
        ctx.enqueue_copy(dst_buf=built.d_ind, src_ptr=u32_ptr(indices).unsafe_offset(first))
    ctx.enqueue_function[_part_offsets_kernel](
        built.d_off.unsafe_ptr(), Int32(n_lists + 1), Int32(first), Int32(rows),
        grid_dim=_blocks(n_lists + 1), block_dim=_TPB,
    )
    ctx.synchronize()
    # the part's host lists are empty: its device buffers are the index
    var index = IvfFlatIndex(
        n_lists, dim, rows, metric, List[Float32](), List[Float32](), List[Int32](), List[UInt32](), List[Float32](),
        List[UInt32](),
    )
    var handle = ivf_resident_register_built(ctx, index^, built^)
    ctx.synchronize()  # the list norms of a mode that reads them
    return handle


# ---------------------------------------------------------------- one search over the parts


def ivf_parts_room_run(parts: Int, m: Int, k: Int) raises -> Int:
    """The room of a search of `m` queries and `k` neighbors over `parts` parts, on the calling thread's device (the one
    that merges); its number."""
    ivf_search_extent_words(m, k, 1)
    if parts < 1 or m < 1 or k < 1:
        raise Error("ivf_flat search: n_queries and k must be positive, got " + String(m) + " and " + String(k))
    ivf_arrays_check_cells(parts * m, k, String("parts * m * k"))
    var ctx = process_ctx[IVF_DEVCTX_SLOT]()
    return ivf_room_open(ctx, parts, m, k)


def ivf_parts_room_release_run(room: Int) raises:
    ivf_room_close(room)


def _placed[D: DType](
    ctx: DeviceContext, room_ctx: DeviceContext, mut made: DeviceBuffer[D], mut room: DeviceBuffer[D], first: Int,
    count: Int, cross: Bool,
) raises:
    """`made`'s `count` words copied to the room's words from `first`: the part's own place, no other part writes it."""
    var place = DeviceBuffer[D](
        room_ctx, room.unsafe_ptr().unsafe_offset(first).unsafe_origin_cast[MutAnyOrigin](), count, owning=False)
    transfer_bytes[D](ctx, room_ctx, made, place, count, cross)
    room_ctx.synchronize()
    _ = place^


def ivf_part_search_run(
    handle: Int, room: Int, part: Int, queries: Int, n: Int, dim: Int, n_lists: Int, metric: Int, n_probes: Int,
) raises -> Int:
    """The search of part `handle` (its `n` rows) on the calling thread's device, its answer put into place `part` of
    `room`. Returns the words of the answer that passed through host memory: 0, but between two AMD devices, whose copies
    are staged (core/multi_gpu.mojo `transfer_bytes`)."""
    ivf_resident_check(handle, n, dim, n_lists, metric)
    var held = ivf_room_lease(room)
    ref place = held[]
    if part < 0 or part >= place.parts:
        raise Error("ivf_flat: part " + String(part) + " of a search over " + String(place.parts))
    var m = place.m
    var k = place.k
    var ctx = process_ctx[IVF_DEVCTX_SLOT]()
    var dq = upload_f32_addr(ctx, queries, m * dim)
    var found = _first_over_bound(ctx, dq, m * dim)
    if found >= 0:
        ivf_validate_data(read_f32(queries, m * dim), m, dim, "queries")  # the refusal in its own words, by row and column
        raise Error("ivf_flat: queries value at flat position " + String(found) + " is not finite or has magnitude at or"
                    + " above 2^63 (device scan).")
    var lease = ivf_resident_lease(handle)
    ref mine = lease[]
    var cells = ivf_flat_search_cells(ctx, mine.index, mine.dev, IvfFlatSearchParams(n_probes), dq, m, k)
    _ = lease^  # the part's buffers live through the search (complete on return)
    _ = dq^
    var cross = place.device != Int(ctx.id())
    var room_ctx = driver_process_ctx[IVF_DEVCTX_SLOT](place.device)
    _placed(ctx, room_ctx, cells.dist, place.dist, part * m * k, m * k, cross)
    _placed(ctx, room_ctx, cells.ids, place.ids, part * m * k, m * k, cross)
    _placed(ctx, room_ctx, cells.counts, place.counts, part * m, m, cross)
    _ = cells^  # past the waits of the copies that read them
    _ = held^
    comptime if TARGET_HAS_AMD_GPU:
        if cross:
            return m * (2 * k + 1)
    return 0


# ---------------------------------------------------------------- the merge


@always_inline
def _real_cells(ids: _U32, counts: _I32, row: Int, k: Int) -> Int:
    """The real cells of one part's row (`row`: part * m + query): min(k, its count), less any the scan left empty (they
    lie at the end of the row, with the id IVF_OUT_OF_BOUNDS_RECORD)."""
    var c = Int(counts.unsafe_load(row))
    if c > k:
        c = k
    while c > 0 and ids.unsafe_load(row * k + c - 1) == IVF_OUT_OF_BOUNDS_RECORD:
        c -= 1
    return c


def _parts_merge_kernel(
    dist: _F32, ids: _U32, counts: _I32, parts_in: Int32, m_in: Int32, k_in: Int32, out_dist: _F32, out_ids: _U32,
):
    """One thread per candidate cell (part s, query q, rank j in the part's row): its place in the merged row is j plus,
    for every other part, how many of that part's cells of q come before it, a binary search in a row that ascends by the
    same key. THE KEY, on every vendor: (the squared distance's sortable bits, the original id), an equal pair (which no
    index holds) by part. The key is total, so the places 0 .. k - 1 are each written by exactly one thread, or by none
    where the parts hold fewer than k (the short-fill is there already). Integer compares only."""
    var c = launch_tid()
    var parts = Int(parts_in)
    var m = Int(m_in)
    var k = Int(k_in)
    if c >= parts * m * k:
        return
    var row = c // k
    var j = c - row * k
    if j >= _real_cells(ids, counts, row, k):
        return
    var s = row // m
    var q = row - s * m
    var d = dist.unsafe_load(c)
    var key = float_to_sortable(bitcast[DType.uint32](d))
    var id = ids.unsafe_load(c)
    var place = j
    for t in range(parts):
        if t == s:
            continue
        var other = t * m + q
        var lo = 0
        var hi = _real_cells(ids, counts, other, k)
        while lo < hi:
            var mid = (lo + hi) // 2
            var their_key = float_to_sortable(bitcast[DType.uint32](dist.unsafe_load(other * k + mid)))
            var their_id = ids.unsafe_load(other * k + mid)
            if their_key < key or (their_key == key and (their_id < id or (their_id == id and t < s))):
                lo = mid + 1
            else:
                hi = mid
        place += lo
        if place >= k:
            return
    out_dist.unsafe_store(q * k + place, d)
    out_ids.unsafe_store(q * k + place, id)


def _parts_counts_kernel(counts: _I32, parts_in: Int32, m_in: Int32, out_counts: _I32):
    """A query's candidate count over all the parts (an integer sum: at most the index's rows)."""
    var q = launch_tid()
    var m = Int(m_in)
    if q < m:
        var total = Int32(0)
        for s in range(Int(parts_in)):
            total += counts.unsafe_load(s * m + q)
        out_counts.unsafe_store(q, total)


def ivf_parts_merge_run(room: Int, metric: Int, distances: Int, ids: Int, candidates: Int) raises:
    """The parts' answers in `room` merged on the calling thread's device, the room's own, and written to the caller's
    arrays: m x k distances (rooted where the metric has a root), m x k int32 original ids (-1 past a query's
    candidates) and m candidate counts."""
    var rooted = not postprocess_distances_is_identity(metric)
    var ctx = process_ctx[IVF_DEVCTX_SLOT]()
    var held = ivf_room_lease(room)
    ref place = held[]
    if place.device != Int(ctx.id()):
        raise Error("ivf_flat: the parts are merged on device " + String(place.device) + ", where their answers lie")
    var m = place.m
    var k = place.k
    var cells = place.parts * m * k
    var od = ctx.enqueue_create_buffer[DType.float32](m * k)
    var oi = ctx.enqueue_create_buffer[DType.uint32](m * k)
    var oc = ctx.enqueue_create_buffer[DType.int32](m)
    ctx.enqueue_memset(od, ivf_out_of_bounds_distance())
    ctx.enqueue_memset(oi, IVF_OUT_OF_BOUNDS_RECORD)
    ctx.enqueue_function[_parts_merge_kernel](
        place.dist.unsafe_ptr(), place.ids.unsafe_ptr(), place.counts.unsafe_ptr(),
        Int32(place.parts), Int32(m), Int32(k), od.unsafe_ptr(), oi.unsafe_ptr(),
        grid_dim=_blocks(cells), block_dim=_TPB,
    )
    ctx.enqueue_function[_parts_counts_kernel](
        place.counts.unsafe_ptr(), Int32(place.parts), Int32(m), oc.unsafe_ptr(), grid_dim=_blocks(m), block_dim=_TPB,
    )
    if rooted:
        ivf_sqrt_device(ctx, od, m * k)
    # the id past a query's candidates, IVF_OUT_OF_BOUNDS_RECORD, is the int32 word -1
    ctx.enqueue_copy(dst_ptr=f32_ptr(distances), src_buf=od)
    ctx.enqueue_copy(dst_ptr=u32_ptr(ids), src_buf=oi)
    ctx.enqueue_copy(dst_ptr=i32_ptr(candidates), src_buf=oc)
    ctx.synchronize()
    _ = held^
    _ = od^
    _ = oi^
    _ = oc^
