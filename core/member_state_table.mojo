# SPDX-License-Identifier: Apache-2.0
"""THE C STATES' TABLE (lane PASS2-WIRE, 2026-12-06; the design of ~/mojolearn-evidence/briefs-20261205/afam2-d-RESULT.md
section 2 D2): every member state the C library makes, kept with the ROUTE it was made on, so the route is resolved
ONCE, at the state's construction (core/member_route_resolve.mojo `member_route`, with the estimator's kind), and every
later C call of the state reads it back in constant time: no lock, no scan, no route resolution, no metadata call.

  member_state_mint(plan, state)     once per construction (locked): the C handle of a new state
  member_state_at(family, handle)    every C call of a state (NO lock): the entry, its plan and the member's state word
  member_state_release(handle)       once per free (locked)

THE HANDLE is opaque to every adapter (capi/mojolearn_core.h): (generation << 32) | (slot + 1), never 0. The member's
own state word (`entry.state`) is what the member is called with.

THE RECORD (lane CAPI-STATE, 2026-12-06): the entry also holds the state's record (core/member_schema_state.mojo
`MemberSchemaRecord`: its schema estimator, kind, capability mask and class name, the named values it was made from,
its call words and call-stage refusal, its SCORE composition, its pending methods, its fitted shape and the labels
of a fit on numeric labels), made ONCE at construction and handed to mint. Before, the record, the named values and
the labels were three process-wide stores (`MojolearnMemberSchemaStatesV2`, `MojolearnCapiNamedStatesV5`,
`MojolearnMemberLabelsV1`) that every C call locked and scanned (all live states) to find its own; now the one
`member_state_at` read below reaches it: no lock, no scan, no copy. A fit writes what it changed into the entry
(`MemberSchemaRecord.keep_fit`), an import forgets the fit (`forget_fit`), release drops the record.

THE STORE: one process-wide named slot (`MojolearnMemberStateTableV2`, core/shared_slot.mojo) of fixed chunks of 256
entries that never move (the member stores' form: hdbscan/hdbscan_member.mojo "a process-wide store of fixed chunks"),
found through `addresses`, a list of _CHUNKS chunk addresses sized once at creation and never grown, so a reader takes
no lock: the slot index picks the chunk word, the entry is compared by generation and family. One lock word, taken
only by mint and release. Using a state concurrently with its free stays the caller's contract, as before.

SECOND BINARY: only the C library imports this file (capi/mojolearn_core_capi.mojo). Two C libraries loaded in one
process (a CPU and a GPU column) share the slot by name, with the same source and layout; an entry holds the plan of
the library that made it (its compile-time entries), so a handle used through the other library still runs the
making library's kernels, as the header's lifetime rule says a state belongs to its library.

Cost: mint and release are one locked append / free-list operation each; `member_state_at` is one named-slot fetch
(the runtime's hash of the name, as every member store's accessor) and four integer compares, and it is the only
lookup a C call of a state makes. Serial by nature (one state per call).
"""
from std.sys.info import size_of
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.member_schema_state import MemberSchemaRecord
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime _CHUNK = 256
#: The chunk words of the table, fixed at creation: at most _CHUNKS * _CHUNK (1,048,576) live C states at once.
comptime _CHUNKS = 4096
comptime _INDEX_SPAN = 4294967296  # 2^32: the slot field of a handle


struct MemberStateEntry(Copyable, Movable, Defaultable):
    """One C state: its generation (bumped at every mint of the slot), whether it is live, its family, the member's
    own state word, the plan it was made on and its record (module note)."""
    var generation: Int
    var live: Bool
    var family: Int
    var state: Int
    var plan: MemberPlan
    var record: MemberSchemaRecord

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.family = -1
        self.state = 0
        self.plan = MemberPlan()
        self.record = MemberSchemaRecord()


struct MemberStateTable(Defaultable, Movable):
    var lock: List[Int64]
    var chunks: List[List[MemberStateEntry]]
    var addresses: List[Int]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION); `addresses` is sized
        # here once and never grows, so a reader may index it with no lock
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.chunks = List[List[MemberStateEntry]]()
        self.addresses = List[Int](length=_CHUNKS, fill=0)
        self.free = List[Int]()
        self.count = 0


# V2 (lane CAPI-STATE): MemberStateEntry gained `record`; a new name, so no library built with the V1 entry layout
# ever shares this table
comptime _TABLE = SharedSlot[MemberStateTable, "MojolearnMemberStateTableV2", 2]
comptime MemberStatePtr = MutPointer[MemberStateEntry, MutUntrackedOrigin]


def _refused(family: Int, handle: Int) -> Error:
    return Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live "
        + member_family_name(family) + " state")


def member_state_mint(var plan: MemberPlan, state: Int, var record: MemberSchemaRecord) raises -> Int:
    """Keep `plan`, the member's `state` word and its `record` in a free slot and return its C handle. Once per
    construction."""
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(table[].free) > 0:
            index = table[].free.pop()
        else:
            if table[].count >= _CHUNKS * _CHUNK:
                raise Error("RuntimeError: mojolearn core C API: more than " + String(_CHUNKS * _CHUNK)
                    + " live member states")
            if table[].count == len(table[].chunks) * _CHUNK:
                table[].chunks.append(List[MemberStateEntry](length=_CHUNK, fill=MemberStateEntry()))
                # the new chunk's buffer never moves (the chunk is never grown); its address is published here
                table[].addresses[len(table[].chunks) - 1] = Int(table[].chunks[len(table[].chunks) - 1].unsafe_ptr())
            index = table[].count
            table[].count += 1
        var entry = MemberStatePtr(unsafe_from_address=table[].addresses[index // _CHUNK]
            + (index % _CHUNK) * size_of[MemberStateEntry]())
        entry[].generation += 1
        if entry[].generation >= 2147483647:
            entry[].generation = 1  # wraps far beyond any stale handle's lifetime
        entry[].family = plan.family
        entry[].state = state
        entry[].plan = plan^
        entry[].record = record^
        entry[].live = True
        return entry[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def member_state_at(family: Int, handle: Int) raises -> MemberStatePtr:
    """The live entry of `handle`, a state of `family` (NO lock: the chunk words never move); a stale, foreign or
    made-up handle is refused in words. Every C call of a state."""
    if handle <= 0:
        raise _refused(family, handle)
    var index = handle % _INDEX_SPAN - 1
    var generation = handle // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        raise _refused(family, handle)
    var table = _TABLE.get_or_create_ptr()
    var base = table[].addresses.unsafe_ptr()[index // _CHUNK]
    if base == 0:
        raise _refused(family, handle)
    var entry = MemberStatePtr(unsafe_from_address=base + (index % _CHUNK) * size_of[MemberStateEntry]())
    if not entry[].live or entry[].generation != generation or entry[].family != family:
        raise _refused(family, handle)
    return entry


def member_state_find(handle: Int) raises -> MemberStatePtr:
    """The live entry of `handle` of ANY family (NO lock, as `member_state_at`), for a caller that holds a handle
    without its family: a nested estimator handed to a meta-estimator (core/meta_admit.mojo, spec 3.3). A stale or
    made-up handle is refused in words. Once per nested estimator per construction (lane E0 SHARED NEED 1, applied
    by lane RECONCILE)."""
    if handle <= 0:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    var index = handle % _INDEX_SPAN - 1
    var generation = handle // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    var table = _TABLE.get_or_create_ptr()
    var base = table[].addresses.unsafe_ptr()[index // _CHUNK]
    if base == 0:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    var entry = MemberStatePtr(unsafe_from_address=base + (index % _CHUNK) * size_of[MemberStateEntry]())
    if not entry[].live or entry[].generation != generation:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    return entry


def member_state_release(handle: Int):
    """Forget `handle`'s entry (its plan and its record) and free its slot for a later mint. Never raises; a handle
    that is not live is left alone. Once per free."""
    if handle <= 0:
        return
    var index = handle % _INDEX_SPAN - 1
    var generation = handle // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        return
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        var base = table[].addresses.unsafe_ptr()[index // _CHUNK]
        if base != 0:
            var entry = MemberStatePtr(unsafe_from_address=base + (index % _CHUNK) * size_of[MemberStateEntry]())
            if entry[].live and entry[].generation == generation:
                entry[].live = False
                entry[].state = 0
                entry[].plan = MemberPlan()
                entry[].record = MemberSchemaRecord()  # its lists go with the state
                table[].free.append(index)
        shared_slot_unlock(lock)
    except:
        pass
