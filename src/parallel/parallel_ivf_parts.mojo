# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IVF INDEX'S PARTS ON SEVERAL DEVICES (lane w540-p4, 2026-12-20; docs/plans/NO_DUPLICATES_2026-12-20.md P4 and
section 6: "merged into devices=, keeping reusable state"): what `IVFIndex(devices=...)` keeps between searches.

WHAT IT REPLACES. The deleted class `the retired distributed IVF holder` (parallel/parallel_member.mojo kind 4, recoverable at the
lane's base commit d0395fab68) kept the same words in its holder: the source index's plan, one prepared handle per part
with its device, rows and first stored row, the global-id map and the search words. The holder was made by
`the retired distributed IVF holder.from_index(index, devices)`; now the index's own `devices` makes it, at the first search of each
fit (parallel/parallel_devices_neighbors.mojo `devices_ivf_search`), and every later search of that fit reuses it.

WHERE IT LIVES. One heap `ParIvfShards` per (index state, fit, device list), kept in the parallel twin cache
(core/par_twin_cache.mojo) under the tag PAR_TWIN_IVF (parallel/parallel_drive.mojo), so it goes with the index: a refit
makes it stale (the cache is keyed by the fit epoch), the index's free releases it (core/member_state_ops.mojo
`member_state_free` -> `par_twin_release_handle`), and the cache's sweep frees a stale one. This file is a leaf (it
imports no parallel driver) so that the cache's release can free a parts record by its tag.

CARE: the release binds each part's device in turn and releases its handle: once per parts record, never per search.
State: none of its own (the record is the cache's); a CPU and a GPU library may both compile this file."""
from std.memory.alloc import unsafe_alloc
from core.member_abi import MemberPlan
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from ivf.ivf_entry_table import ivf_index_release_call


struct ParIvfShards(Movable):
    """One IVF index cut over several devices (module note): the index's plan (its IVF table: route.third), one
    prepared handle per part with the part's device, rows and first stored row, the global-id map (int32, one per
    stored row) and the search words (features, lists, metric code, n_neighbors, n_probes)."""
    var ivf_plan: MemberPlan
    var part_handles: List[Int]
    var part_devices: List[Int]
    var part_rows: List[Int]
    var part_starts: List[Int]
    var id_map: List[Int32]
    var n_features: Int
    var n_lists: Int
    var metric: Int
    var k: Int
    var n_probes: Int

    def __init__(out self):
        self.ivf_plan = MemberPlan()
        self.part_handles = List[Int]()
        self.part_devices = List[Int]()
        self.part_rows = List[Int]()
        self.part_starts = List[Int]()
        self.id_map = List[Int32]()
        self.n_features = 0
        self.n_lists = 0
        self.metric = 0
        self.k = 0
        self.n_probes = 0


comptime ParIvfShardsP = MutPointer[ParIvfShards, MutUntrackedOrigin]


def par_ivf_shards_heap() -> Int:
    """A new empty parts record on the heap (its address is what the twin cache keeps)."""
    var made = unsafe_alloc[ParIvfShards](1)
    made.unsafe_write(ParIvfShards())
    return Int(made)


def par_ivf_shards_release(shards: ParIvfShardsP):
    """Release every prepared part on its own device (best effort: a release has nothing to report), once."""
    for p in range(len(shards[].part_handles)):  # driver-loop: over the parts (one release each)
        var handle = shards[].part_handles[p]
        if handle == 0:
            continue
        try:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                var one = List[Int](length=1, fill=shards[].part_devices[p])
                device_plan_enter(one, DEVICE_PLAN_WORKER)
            try:
                ivf_index_release_call(shards[].ivf_plan.route.third.call, handle)
            finally:
                comptime if not MEMBER_ROUTE_COLUMN_HOST:
                    device_plan_exit()
        except:
            pass  # a release has nothing to report: the call's own outcome stands
        shards[].part_handles[p] = 0
    shards[].part_handles = List[Int]()


def par_ivf_shards_free(address: Int):
    """Release a heap parts record's parts and free it (the twin cache's release of a PAR_TWIN_IVF entry)."""
    if address == 0:
        return
    var shards = ParIvfShardsP(unsafe_from_address=address)
    par_ivf_shards_release(shards)
    shards.unsafe_deinit_pointee()
    shards.unsafe_free()
