# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-resident IVF-Flat index (lane/py-dn-ann, 2026-09-28): the
closure of DEVIATION 1804.

`IVFIndex.search` used to hand the five index arrays to the binding on
every call, which copied them into host lists, validated them, uploaded the
centroids and the list data, recomputed the list norms, downloaded them and
rebuilt the host CSR layout, all before the first query was scored (about
0.1 to 0.3 s per call at 1M x 128). cuVS keeps the index on the device from
`build` to the last `search`; this file gives `IVFIndex` the same residency
through a handle: `ivf_flat_index_prepare` admits the arrays ONCE
(`ivf_validate_index_arrays`, the same refusals) and keeps the index and its
`IvfFlatDevice` (ivf_flat_search.mojo), every later search names the handle
and uploads only its queries, and the handle is released when the Python
instance drops it (a refit, an extend, collection).

The registry is `neighbors/resident_index.mojo`'s (FOREST-RESIDENT-1): one
process-wide `_Global` keyed by a monotonically increasing integer handle,
with its own lock (core/registry_lock.mojo, one dictionary step; lane
lock-device: before, the GIL, then the core's process lock).
The buffers live on the binding's one process-lifetime context
(`process_ctx`), which outlives every entry.

WHAT DOES NOT CHANGE. `ivf_flat_search_prepared` is the body every search
ran after its own preparation: the same statements over the same bytes, so
a search through a handle returns the bits a one-shot search returns (the
ivf, ivf-euclidean and ivf-filter lanes, base against head, both columns).

SEVERAL DEVICES (ivf/parts_device.mojo). A part of an index is an entry of
this registry like any other: a resident index of the part's rows, on the
part's device, whose ids are the whole index's.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr
from ivf.impl.neighbors.ivf_flat.ivf_flat_build import IvfFlatBuildDevice
from ivf.impl.neighbors.ivf_flat.ivf_flat_index import IvfFlatIndex, IvfFlatSearchParams
from ivf.impl.neighbors.ivf_flat.ivf_flat_search import (
    IvfFlatDevice,
    IvfSearchResult,
    ivf_flat_search_prepared,
)
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import ArcPointer

#: The IVF family's ONE process-lifetime DeviceContext a device (core/neural_context.mojo `process_ctx`): the buffers of
#: the registry below are its buffers.
comptime IVF_DEVCTX_SLOT = "MojolearnIvfContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnIvfContextFastV3"


struct ResidentIvfFlat(Movable):
    """One admitted index: its host arrays (the per-query path gathers from
    them) and its prepared device side."""

    var index: IvfFlatIndex
    var dev: IvfFlatDevice
    # the GPU the buffers lie on: the parts of an index over several devices read it (ivf/parts_device.mojo)
    var device: Int

    def __init__(out self, ctx: DeviceContext, var index: IvfFlatIndex) raises:
        self.dev = IvfFlatDevice(ctx, index)
        self.index = index^
        self.device = Int(ctx.id())

    def __init__(
        out self, ctx: DeviceContext, var index: IvfFlatIndex, var built: IvfFlatBuildDevice
    ) raises:
        """A RESIDENT build's index (lane gap-ivf, 2026-10-08), or a part's:
        the device buffers it left behind, no upload; `index.list_data`
        empty."""
        self.dev = IvfFlatDevice(ctx, index, built^)
        self.index = index^
        self.device = Int(ctx.id())


struct IvfPartsRoom(Movable):
    """The room of ONE search over an index's parts, on the device that merges them: `parts` answers side by side, each
    m x k squared distances, m x k original ids and m candidate counts. Made by the merging device, filled by each part's
    own device in its place, read by the merge and freed on the merging device (ivf/parts_device.mojo)."""

    var device: Int
    var parts: Int
    var m: Int
    var k: Int
    var dist: DeviceBuffer[DType.float32]
    var ids: DeviceBuffer[DType.uint32]
    var counts: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, parts: Int, m: Int, k: Int) raises:
        self.device = Int(ctx.id())
        self.parts = parts
        self.m = m
        self.k = k
        self.dist = ctx.enqueue_create_buffer[DType.float32](parts * m * k)
        self.ids = ctx.enqueue_create_buffer[DType.uint32](parts * m * k)
        self.counts = ctx.enqueue_create_buffer[DType.int32](parts * m)
        ctx.synchronize()  # the memory exists before another device's queue writes it


struct IvfFlatRegistry(Defaultable, Movable):
    # THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): before, the GIL and then the core's
    # process lock guarded this Dict. Now its own lock, held for ONE dictionary step (insert, pop, or the copy of a
    # lease); the upload, the search, the export copy and the device frees run outside it, on the lease (an
    # ArcPointer copy: a release on another thread drops only the registry's reference).
    var lock: RegistryLock
    var entries: Dict[Int, ArcPointer[ResidentIvfFlat]]
    # the rooms of the running searches over several devices, under the same lock and numbers
    var rooms: Dict[Int, ArcPointer[IvfPartsRoom]]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.entries = Dict[Int, ArcPointer[ResidentIvfFlat]]()
        self.rooms = Dict[Int, ArcPointer[IvfPartsRoom]]()
        self.next_id = 1


# V2 (lane lock-device): the lock and the ArcPointer entries; name and version move together. V3 (lane w1139): an entry
# holds its device's number in place of the partial-storage flag, and the registry the rooms.
comptime IVF_FLAT_REGISTRY = SharedSlot[IvfFlatRegistry, ( "MojolearnIvfFlatResidentIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnIvfFlatResidentFastV3" ), 3]


def _ivf_insert(var entry: ResidentIvfFlat) raises -> Int:
    """One locked step: a new handle for `entry` (prepared outside the lock)."""
    var state = IVF_FLAT_REGISTRY.get_or_create_ptr()
    var lease = ArcPointer[ResidentIvfFlat](entry^)
    var hold = RegistryHold(state[].lock.at())
    if state[].next_id == 9223372036854775807:
        hold.give()
        raise Error("resident IVF-Flat index handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    state[].entries[handle] = lease^
    hold.give()
    return handle


def ivf_room_open(ctx: DeviceContext, parts: Int, m: Int, k: Int) raises -> Int:
    """A room for one search over `parts` parts, on `ctx`'s device; its number (`ivf_room_close` frees it)."""
    var lease = ArcPointer[IvfPartsRoom](IvfPartsRoom(ctx, parts, m, k))
    var state = IVF_FLAT_REGISTRY.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    var room = state[].next_id
    state[].next_id += 1
    state[].rooms[room] = lease^
    hold.give()
    return room


def ivf_room_lease(room: Int) raises -> ArcPointer[IvfPartsRoom]:
    """One locked step: a counted copy of `room`'s entry."""
    var state = IVF_FLAT_REGISTRY.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if room not in state[].rooms:
        hold.give()
        raise Error("unknown or closed room of an IVF-Flat search over several devices")
    var lease = state[].rooms[room].copy()
    hold.give()
    return lease^


def ivf_room_close(room: Int) raises:
    """Free a room, on the thread and device that opened it, after every part's call has returned."""
    var state = IVF_FLAT_REGISTRY.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if room not in state[].rooms:
        hold.give()
        raise Error("unknown or closed room of an IVF-Flat search over several devices")
    var closed = state[].rooms.pop(room)
    hold.give()
    _ = closed^  # the device frees run here, after the registry step


def ivf_resident_lease(handle: Int) raises -> ArcPointer[ResidentIvfFlat]:
    """One locked step: a counted copy of `handle`'s entry (the caller works on it outside the lock)."""
    var state = IVF_FLAT_REGISTRY.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released resident IVF-Flat index handle")
    var lease = state[].entries[handle].copy()
    hold.give()
    return lease^


def ivf_resident_prepare(ctx: DeviceContext, var index: IvfFlatIndex) raises -> Int:
    """Upload and prepare the index once; the handle every later search names."""
    return _ivf_insert(ResidentIvfFlat(ctx, index^))


def ivf_resident_register_built(
    ctx: DeviceContext, var index: IvfFlatIndex, var built: IvfFlatBuildDevice
) raises -> Int:
    """Register a resident build (`ivf_flat_build_resident`) under a new
    handle: `IVFIndex.fit`'s index stays on the device until its first
    `search` and every later one (lane gap-ivf, plan section 6 item 1)."""
    return _ivf_insert(ResidentIvfFlat(ctx, index^, built^))


def ivf_resident_export_list_data(ctx: DeviceContext, handle: Int, dst_addr: Int, count: Int) raises:
    """The handle's n_rows x dim list vectors written to the caller's float32
    buffer at `dst_addr` (`IVFIndex.list_data_`, made on first read: `save`,
    a pickle, `extend` or a clone; never inside fit or search, over several
    devices either). One device copy into a staging host buffer, one memcpy."""
    var lease = ivf_resident_lease(handle)
    ref e = lease[]
    var n = e.index.n_rows * e.index.dim
    if count != n:
        raise Error(
            "ivf_flat_index_export: the buffer holds " + String(count)
            + " words, the index " + String(n)
        )
    if n == 0:
        return
    if dst_addr == 0:
        raise Error("ivf_flat_index_export: null buffer address")
    var host = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=e.dev.dlist_data)
    ctx.synchronize()
    unsafe_memcpy(dest=f32_ptr(dst_addr), src=host.unsafe_ptr(), count=n)
    _ = host^
    _ = lease^  # the entry lives past the copy


def ivf_resident_release(handle: Int) raises:
    """Drop the index; a released handle is refused by every later call."""
    var state = IVF_FLAT_REGISTRY.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released resident IVF-Flat index handle")
    var released = state[].entries.pop(handle)
    hold.give()
    # the device frees run here, after the registry step (the last lease frees the buffers)
    _ = released^


def ivf_resident_check(handle: Int, n_rows: Int, dim: Int, n_lists: Int, metric: Int) raises:
    """The handle exists and holds the index the call names."""
    var lease = ivf_resident_lease(handle)
    ref e = lease[]
    if (
        e.index.n_rows != n_rows or e.index.dim != dim or e.index.n_lists != n_lists
        or e.index.metric != metric
    ):
        raise Error(
            "ivf_flat_index_search: the handle holds another index (n="
            + String(e.index.n_rows) + " dim=" + String(e.index.dim) + " n_lists="
            + String(e.index.n_lists) + " metric=" + String(e.index.metric)
            + ") than the call names"
        )
    _ = lease^


def ivf_resident_n_rows(handle: Int) raises -> Int:
    var lease = ivf_resident_lease(handle)
    var rows = lease[].index.n_rows
    _ = lease^
    return rows


def ivf_resident_search(
    ctx: DeviceContext,
    handle: Int,
    queries: List[Float32],
    n_queries: Int,
    k: Int,
    n_probes: Int,
    keep: List[Int32],
) raises -> IvfSearchResult:
    """`ivf_flat_search_host` over the handle's prepared index."""
    var lease = ivf_resident_lease(handle)
    ref e = lease[]
    var sp = IvfFlatSearchParams(n_probes)
    var trace = IdentityTrace()
    var found = ivf_flat_search_prepared(
        ctx, trace, e.index, e.dev, sp, queries, n_queries, k, keep=keep,
    )
    _ = lease^  # the entry's buffers live through the search
    return found^
