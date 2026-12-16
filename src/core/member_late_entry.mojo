# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LATE-BOUND MEMBER ENTRIES (lane wire-core2, 2026-12-07): a member whose body calls the core's host door cannot be
imported by its route row, because the door imports the resolver and the resolver imports every route row. Two such
module cycles existed (found by reading the imports; the edges are in wire-core2-RESULT.md):

  core/member_route_resolve -> core/member_route_rows_parallel -> core/parallel_member -> core/member_host_door
      -> core/member_route_resolve                     (PARALLEL 76: the holders fit and query their wrapped states)
  core/member_route_resolve -> core/member_route_rows_nnscvi -> autograd/scvi_member -> autograd/scvi_archive
      -> core/archive_member_common -> core/member_host_door -> core/member_route_resolve        (NN_SCVI 69)

A cycle or a mutual recursion across these modules can make the compiler hang with no message (AGENTS.md part 6). The
break: such a route row takes its member entry from THIS leaf (it imports no member, no door, no resolver), where the
module that already imports the member above the door (core/member_state_ops.mojo, the C library's one construction
and clone path) PUBLISHES it once before the first construction of the family (`member_late_publish`). The row reads
it once per state's construction (`member_late_entry`, under the slot's lock); no call pays anything.

THE SLOT. One process-wide named slot per (vendor, numeric mode) of the library (core/shared_slot.mojo: a name is
shared by every module of the process, so the CPU and a GPU library, or an identical and a fast one, each keep their
own entries and never call another library's member). Append-only; a repeated publication of a family is a no-op.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_route_rule import MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE


struct MemberLateEntries(Defaultable, Movable):
    """The published member entries of one library: `families[i]`'s entry is `entries[i]`; `lock` one lock word."""
    var lock: List[Int64]
    var families: List[Int]
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo FIRST CREATION: the init may run more than once)
        self.lock = List[Int64](length=1, fill=0)
        self.families = List[Int]()
        self.entries = List[NativeDescriptorCall]()


comptime _V0M0 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV0M0V1", 1]
comptime _V0M1 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV0M1V1", 1]
comptime _V1M0 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV1M0V1", 1]
comptime _V1M1 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV1M1V1", 1]
comptime _V2M0 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV2M0V1", 1]
comptime _V2M1 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV2M1V1", 1]
comptime _V3M0 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV3M0V1", 1]
comptime _V3M1 = SharedSlot[MemberLateEntries, "MojolearnMemberLateEntriesV3M1V1", 1]

comptime _LatePtr = MutPointer[MemberLateEntries, MutUntrackedOrigin]


def _late() raises -> _LatePtr:
    """This library's slot (its vendor and mode are compile-time words: one branch is compiled)."""
    var at = 0
    comptime if MEMBER_ROUTE_VENDOR == 0 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V0M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 0 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V0M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 1 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V1M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 1 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V1M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 2 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V2M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 2 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V2M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR >= 3 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V3M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR >= 3 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V3M0.get_or_create_ptr())
    return _LatePtr(unsafe_from_address=at)


def member_late_publish(family: Int, entry: NativeDescriptorCall) raises:
    """Publish `family`'s member entry for this library (a no-op when it is published). Once per construction of a
    late-bound family, by core/member_state_ops.mojo; one lock and a scan of a list of one or two."""
    var slot = _late()
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].lock.unsafe_ptr()))
    shared_slot_lock(lock)
    var found = False
    for k in range(len(slot[].families)):  # small-loop(the late-bound families: two)
        if slot[].families[k] == family:
            found = True
    if not found:
        slot[].families.append(family)
        slot[].entries.append(entry)
    shared_slot_unlock(lock)


def member_late_entry(family: Int, name: String) raises -> NativeDescriptorCall:
    """`family`'s published member entry, refused in words when none was published (a construction that did not go
    through the C library's construction path). Once per state's construction, by the family's route row."""
    var slot = _late()
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].lock.unsafe_ptr()))
    shared_slot_lock(lock)
    for k in range(len(slot[].families)):  # small-loop(the late-bound families: two)
        if slot[].families[k] == family:
            var entry = slot[].entries[k]
            shared_slot_unlock(lock)
            return entry
    shared_slot_unlock(lock)
    raise Error("RuntimeError: mojolearn core: the " + name + " member (family " + String(family) + ") is made "
        + "through the C library's construction (mojolearn_estimator_new_named): its entry is not published here")
