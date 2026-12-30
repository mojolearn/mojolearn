# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE MERGE OF THE NEAREST ROWS FOUND IN SEVERAL PARTS OF THE FITTED ROWS, ON THE DEVICE (lane w1139). Two searches
over several devices end here: `IVFIndex(devices=...)` (ivf/parts_device.mojo, a part a device) and the k-NN estimators
with `reference_rows_per_shard` (neighbors/shard_room_device.mojo, a part a block of the fitted rows).

THE ROOM. Memory of the device that merges, for one search of m queries over `parts` parts: every part's m x k distances,
m x k row numbers and m counts, side by side. The merging device opens it; every part's device copies its own answer into
its own place (`parts_placed`, device to device); the merging device orders it and closes it. The rooms are numbered in
one table a tier, under its lock (one dictionary step each).

THE ONE ORDER (`identical`, every vendor): a query's answer is its parts' candidates ascending by (distance, row number),
the first k. The distance is the word the part's search selects by: the SQUARED distance for the IVF index, whose root is
taken after the merge; for the k-NN estimators the distance of their metric (the euclidean one is rooted before the
selection, on one device too; the inner product is negated). It is compared by its sortable bits (core/sort_key_words.mojo
`float_to_sortable`: -0.0 before +0.0, every NaN one key after +inf). A candidate's distance does not depend on the part
that holds its row, and row numbers are distinct, so the order is total: the answer is the one-device answer for any number
of parts, whatever the order they arrive in.

REQUIRED OF A PART: its row of a query ascends by that key, its empty places (row number PARTS_NO_ROW) last.

COST of a merge: one launch of parts x m x k threads, each one binary search a part (log2 k steps); no word on the host."""
from std.memory import ArcPointer, bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.driver_device_ctx import driver_process_ctx
from core.launch_words import launch_tid
from core.multi_gpu import transfer_queued
from core.registry_lock import RegistryHold, RegistryLock
from core.segmented_sort import float_to_sortable
from core.shared_slot import SharedSlot

comptime _TPB = 256
comptime _F32 = MutPointer[Float32, MutAnyOrigin]
comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]
#: The row number of a place that holds no row.
comptime PARTS_NO_ROW = UInt32(0xFFFFFFFF)


struct PartsRoom(Movable):
    """The room of ONE search (module note), on device `device`. `merged_dist` / `merged_ids` hold the merged m x k answer
    of a search whose next stage reads it there (the k-NN votes); empty before that merge, and for the IVF index."""

    var device: Int
    var parts: Int
    var m: Int
    var k: Int
    var dist: DeviceBuffer[DType.float32]
    var ids: DeviceBuffer[DType.uint32]
    var counts: DeviceBuffer[DType.int32]
    var merged_dist: List[DeviceBuffer[DType.float32]]
    var merged_ids: List[DeviceBuffer[DType.uint32]]

    def __init__(out self, ctx: DeviceContext, parts: Int, m: Int, k: Int) raises:
        self.device = Int(ctx.id())
        self.parts = parts
        self.m = m
        self.k = k
        self.dist = ctx.enqueue_create_buffer[DType.float32](parts * m * k)
        self.ids = ctx.enqueue_create_buffer[DType.uint32](parts * m * k)
        self.counts = ctx.enqueue_create_buffer[DType.int32](parts * m)
        self.merged_dist = List[DeviceBuffer[DType.float32]]()
        self.merged_ids = List[DeviceBuffer[DType.uint32]]()
        ctx.synchronize()  # the memory exists before another device's queue writes it


struct PartsRooms(Defaultable, Movable):
    """The rooms of the running searches, by number, and their lock."""

    var lock: RegistryLock
    var rooms: Dict[Int, ArcPointer[PartsRoom]]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.rooms = Dict[Int, ArcPointer[PartsRoom]]()
        self.next_id = 1


comptime PARTS_ROOMS = SharedSlot[PartsRooms, ( "MojolearnNeighborPartsRoomsIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeighborPartsRoomsFastV1" ), 1]


def parts_room_open(ctx: DeviceContext, parts: Int, m: Int, k: Int) raises -> Int:
    """A room for one search over `parts` parts, on `ctx`'s device; its number (`parts_room_close` frees it)."""
    if parts < 1 or m < 1 or k < 1:
        raise Error("a search over several parts: the parts, the queries and k must be positive, got " + String(parts)
                    + ", " + String(m) + " and " + String(k))
    # one launch indexes the room's cells with an int32
    if parts > 2147483647 // m or parts * m > 2147483647 // k:
        raise Error("a search over several parts: " + String(parts) + " parts x " + String(m) + " queries x " + String(k)
                    + " neighbors exceed the 2^31 - 1 cells of one merge")
    var lease = ArcPointer[PartsRoom](PartsRoom(ctx, parts, m, k))
    var state = PARTS_ROOMS.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    var room = state[].next_id
    state[].next_id += 1
    state[].rooms[room] = lease^
    hold.give()
    return room


def parts_room_lease(room: Int) raises -> ArcPointer[PartsRoom]:
    """One locked step: a counted copy of `room`'s entry."""
    var state = PARTS_ROOMS.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if room not in state[].rooms:
        hold.give()
        raise Error("unknown or closed room of a search over several parts")
    var lease = state[].rooms[room].copy()
    hold.give()
    return lease^


def parts_room_close(room: Int) raises:
    """Free a room, on the thread and device that opened it, after every part's call has returned."""
    var state = PARTS_ROOMS.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if room not in state[].rooms:
        hold.give()
        raise Error("unknown or closed room of a search over several parts")
    var closed = state[].rooms.pop(room)
    hold.give()
    _ = closed^  # the device frees run here, after the registry step


def parts_words_view[D: DType](
    owner_ctx: DeviceContext, mut whole: DeviceBuffer[D], first: Int, count: Int,
) raises -> DeviceBuffer[D]:
    """`count` words of `whole` from word `first`, on `owner_ctx`, the context the calling thread's record has on its device
    (core/driver_device_ctx.mojo): a view, never a second owner. The caller keeps `whole` past the copies' waits."""
    return DeviceBuffer[D](
        owner_ctx, whole.unsafe_ptr().unsafe_offset(first).unsafe_origin_cast[MutAnyOrigin](), count, owning=False)


def parts_placed(
    ctx: DeviceContext, room_ctx: DeviceContext, mut place: PartsRoom, first_row: Int, rows: Int,
    mut dist: DeviceBuffer[DType.float32], mut ids: DeviceBuffer[DType.uint32], mut counts: DeviceBuffer[DType.int32],
) raises:
    """A part's answer (`rows` x k distances and row numbers, `rows` counts, finished on `ctx`) copied to the room's rows
    from `first_row` (part x m + query): the part's own place, no other part writes it. `room_ctx`: the context the
    calling thread's record has on the room's device. The three copies share one wait on each side; complete on return."""
    var k = place.k
    var to_dist = parts_words_view(room_ctx, place.dist, first_row * k, rows * k)
    var to_ids = parts_words_view(room_ctx, place.ids, first_row * k, rows * k)
    var to_counts = parts_words_view(room_ctx, place.counts, first_row, rows)
    transfer_queued(ctx, room_ctx, dist, to_dist)
    transfer_queued(ctx, room_ctx, ids, to_ids)
    transfer_queued(ctx, room_ctx, counts, to_counts)
    ctx.synchronize()
    room_ctx.synchronize()
    _ = to_dist^
    _ = to_ids^
    _ = to_counts^


@fieldwise_init
struct PartPlace(ImplicitlyCopyable, Movable):  # four Ints, passed by value (box compile cpc1-0002: an implicit copy at a call was refused)
    """Where a part's answer for some of a search's queries goes: `room`, the place `part`, the first of these queries in
    the room (`first`), and `base`, the fitted row the part's row 0 is (a part that numbers its own rows from 0)."""

    var room: Int
    var part: Int
    var first: Int
    var base: Int


def parts_spread_kernel(
    dist: _F32, ids: _U32, rows_in: Int32, width_in: Int32, k_in: Int32, base: Int32, place_dist: _F32,
    place_ids: _U32, place_counts: _I32,
):
    """One thread per place (query, rank) of the part's rows in the room: rank j < width is the part's own candidate, its
    row numbered in the whole fitted set (`base` more); a place past them (a part of fewer than k rows) holds no row."""
    var t = launch_tid()
    var k = Int(k_in)
    if t >= Int(rows_in) * k:
        return
    var q = t // k
    var j = t - q * k
    var width = Int(width_in)
    if j < width:
        place_dist.unsafe_store(t, dist.unsafe_load(q * width + j))
        place_ids.unsafe_store(t, ids.unsafe_load(q * width + j) + UInt32(base))
    else:
        place_dist.unsafe_store(t, bitcast[DType.float32](UInt32(0x7F800000)))  # +inf
        place_ids.unsafe_store(t, PARTS_NO_ROW)
    if j == 0:
        place_counts.unsafe_store(q, width_in)


def _spread(
    ctx: DeviceContext, mut dist: DeviceBuffer[DType.float32], mut ids: DeviceBuffer[DType.uint32], rows: Int,
    width: Int, k: Int, base: Int, mut to_dist: DeviceBuffer[DType.float32], mut to_ids: DeviceBuffer[DType.uint32],
    mut to_counts: DeviceBuffer[DType.int32],
) raises:
    """`parts_spread_kernel` over `rows` x k places, waited."""
    ctx.enqueue_function[parts_spread_kernel](
        dist.unsafe_ptr(), ids.unsafe_ptr(), Int32(rows), Int32(width), Int32(k), Int32(base),
        to_dist.unsafe_ptr(), to_ids.unsafe_ptr(), to_counts.unsafe_ptr(),
        grid_dim=(rows * k + _TPB - 1) // _TPB, block_dim=_TPB,
    )
    ctx.synchronize()


def parts_put[SLOT: StaticString](
    ctx: DeviceContext, into: PartPlace, mut dist: DeviceBuffer[DType.float32], mut ids: DeviceBuffer[DType.uint32],
    rows: Int, width: Int,
) raises -> Int:
    """A part's answer on `ctx` (`rows` queries x `width` candidates, each row ascending by the merge's key, the part's own
    row numbers) put into its place. `SLOT`: the caller's context slot, by which it reaches the room's device. Returns
    the words that passed through host memory: 0, but between two AMD devices (core/multi_gpu.mojo `transfer_queued`).
    One launch, complete on return: on the room's own device it writes the place itself, one wait and no copy; from
    another device three copies follow, three waits in all. Once a query block of a part."""
    var held = parts_room_lease(into.room)
    ref place = held[]
    var k = place.k
    if into.part < 0 or into.part >= place.parts or into.first < 0 or rows < 1 or into.first + rows > place.m or width < 1 or width > k:
        raise Error("a search over several parts: " + String(rows) + " x " + String(width) + " candidates of part "
                    + String(into.part) + " from query " + String(into.first) + " are outside the room of "
                    + String(place.parts) + " x " + String(place.m) + " x " + String(k))
    var at = into.part * place.m + into.first
    if place.device == Int(ctx.id()):
        var pd = place.dist.create_sub_buffer[DType.float32](at * k, rows * k)
        var pi = place.ids.create_sub_buffer[DType.uint32](at * k, rows * k)
        var pc = place.counts.create_sub_buffer[DType.int32](at, rows)
        _spread(ctx, dist, ids, rows, width, k, into.base, pd, pi, pc)
        _ = pd^
        _ = pi^
        _ = pc^
        _ = held^
        return 0
    var sd = ctx.enqueue_create_buffer[DType.float32](rows * k)
    var si = ctx.enqueue_create_buffer[DType.uint32](rows * k)
    var sc = ctx.enqueue_create_buffer[DType.int32](rows)
    _spread(ctx, dist, ids, rows, width, k, into.base, sd, si, sc)  # waited: a copy may run on the room's queue
    var room_ctx = driver_process_ctx[SLOT](place.device)
    parts_placed(ctx, room_ctx, place, at, rows, sd, si, sc)
    _ = sd^  # past the waits of the copies that read them
    _ = si^
    _ = sc^
    _ = held^
    comptime if TARGET_HAS_AMD_GPU:
        return rows * (2 * k + 1)
    return 0


@always_inline
def _real_cells(ids: _U32, counts: _I32, row: Int, k: Int) -> Int:
    """The real cells of one part's row (`row`: part * m + query): min(k, its count), less any its search left empty (they
    lie at the end of the row, with the row number PARTS_NO_ROW)."""
    var c = Int(counts.unsafe_load(row))
    if c > k:
        c = k
    while c > 0 and ids.unsafe_load(row * k + c - 1) == PARTS_NO_ROW:
        c -= 1
    return c


def parts_merge_kernel(
    dist: _F32, ids: _U32, counts: _I32, parts_in: Int32, m_in: Int32, k_in: Int32, out_dist: _F32, out_ids: _U32,
):
    """One thread per candidate cell (part s, query q, rank j in the part's row): its place in the merged row is j plus,
    for every other part, how many of that part's cells of q come before it, a binary search in a row that ascends by the
    same key. THE KEY, on every vendor: (the distance's sortable bits, the row number), an equal pair (which no index
    holds) by part. The key is total, so the places 0 .. k - 1 are each written by exactly one thread, or by none where
    the parts hold fewer than k (the short-fill is there already). Integer compares only."""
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


def parts_merged(
    ctx: DeviceContext, mut place: PartsRoom, mut merged_dist: DeviceBuffer[DType.float32],
    mut merged_ids: DeviceBuffer[DType.uint32], empty: Float32,
) raises:
    """The parts' answers in `place` in the one order (module note), m x k words each, on the room's own device; `empty` and
    PARTS_NO_ROW past a query's candidates. Queued: the caller keeps the room and both buffers past its next wait."""
    if place.device != Int(ctx.id()):
        raise Error("a search over several parts is merged on device " + String(place.device) + ", where the answers lie")
    var cells = place.parts * place.m * place.k
    ctx.enqueue_memset(merged_dist, empty)
    ctx.enqueue_memset(merged_ids, PARTS_NO_ROW)
    ctx.enqueue_function[parts_merge_kernel](
        place.dist.unsafe_ptr(), place.ids.unsafe_ptr(), place.counts.unsafe_ptr(),
        Int32(place.parts), Int32(place.m), Int32(place.k), merged_dist.unsafe_ptr(), merged_ids.unsafe_ptr(),
        grid_dim=(cells + _TPB - 1) // _TPB, block_dim=_TPB,
    )
