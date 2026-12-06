# SPDX-License-Identifier: Apache-2.0
"""The named parameters of each state the C library made BY NAME (lane CAPI, 2026-12-05: ONE TIMING FOR EVERY
ADAPTER). `mojolearn_estimator_new_named` checks only the construct stage (as the Python constructor does) and
keeps the named values here; `mojolearn_member_fit` checks the fit stages with them at the points the Python fit
raises them (core/member_host_door.mojo `member_host_fit_named`); `mojolearn_member_free` drops them.

One process-wide slot (`MojolearnCapiNamedStatesV5`, named by no image; V5: SchemaValue gained the array and dict kinds of ABI 8; V4: a tuple, lane AUDIT-GEN), under its lock word: a put per
construction, a lookup per fit, a drop per free; nothing on a predict. Serial by nature.

A record is keyed by (family, state) (lane ADAPTER-GEN): a handle is unique only within its family's store (each
store mints generation * span + index), so a KMeans state and a StandardScaler state may share the number; keyed by
the state alone, a fit could read the other estimator's named values and a free drop the other's record.
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_schema_types import SchemaValue


struct CapiNamedRecord(Copyable, Movable):
    var family: Int
    var state: Int
    var index: Int
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self, family: Int, state: Int, index: Int, var keys: List[String], var values: List[SchemaValue]):
        self.family = family
        self.state = state
        self.index = index
        self.keys = keys^
        self.values = values^


struct CapiNamed(Defaultable, Movable):
    var lock: List[Int64]
    var records: List[CapiNamedRecord]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.records = List[CapiNamedRecord]()


comptime CAPI_NAMED = SharedSlot[CapiNamed, "MojolearnCapiNamedStatesV5", 5]


def capi_named_put(family: Int, state: Int, index: Int, keys: List[String], values: List[SchemaValue]) raises:
    var slot = CAPI_NAMED.get_or_create_ptr()
    var record = CapiNamedRecord(family, state, index, keys.copy(), values.copy())
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    slot[].records.append(record^)
    shared_slot_unlock(word)


def capi_named_get(family: Int, state: Int) raises -> List[CapiNamedRecord]:
    """The record of `family`'s `state` (a list of one), or an empty list for a state made by
    `mojolearn_member_new`."""
    var found = List[CapiNamedRecord]()
    var slot = CAPI_NAMED.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per fit)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            found.append(slot[].records[i].copy())
            break
    shared_slot_unlock(word)
    return found^


def capi_named_drop(family: Int, state: Int):
    """Forget `family`'s `state` record (at free). Never raises."""
    try:
        var slot = CAPI_NAMED.get_or_create_ptr()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        for i in range(len(slot[].records)):  # small-loop(the live named states, once per free)
            if slot[].records[i].state == state and slot[].records[i].family == family:
                _ = slot[].records.pop(i)
                break
        shared_slot_unlock(word)
    except:
        pass
