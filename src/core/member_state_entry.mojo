# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A C STATE'S ENTRY AND ITS LOOKUP (lane w58-finish, 2026-12-13): the entry and table structs, the table's process
slot, this library's word and the two lock-free lookups `member_state_at` and `member_state_find`, moved word for
word out of core/member_state_table.mojo, which imports all of them back (every importer of that module finds them
where it did; the module note there describes the table, the handle and the record).

Why a leaf. A module that only READS a state it is handed (a function entry that takes an estimator handle, a member
that reads a nested state's family and state word) needs the entry's layout and the lookup, and none of the table's
writers: mint, release, the holds, the deferred free, the two-state locks, and the process lock they import
(core/process_lock.mojo). A unit whose modules only read states imports this leaf and compiles none of those.

What it cannot leave out: the entry holds its record by value (`MemberSchemaRecord`, core/member_schema_state.mojo),
so the entry's size and every field offset need that type; a reader of an entry compiles the record's type with it.

DIRECT CALLS, as before: the same two functions (no lock, one named-slot fetch, the integer compares), now in this
module; no seam, no table of entries, no late binding. ONE SLOT: `_TABLE` is declared here once and the table module
takes it from here, so there is one declaration of the process slot `MojolearnMemberStateTableV32` in the tree, with
the same name, version and layout as before.
"""
from std.sys.info import size_of
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_schema_state import MemberSchemaRecord
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

#: THIS LIBRARY'S WORD (ABI 9, lane P3-W1): (device * 4 + vendor) * 2 + mode, the plan table's section form
#: (core/function_route.mojo `_PLANS_SECTION`). Kept in each entry at mint, so a caller that holds a handle of ANY
#: library loaded in the process (the table is shared by name) can tell a state of another library (another column or
#: mode) apart from its own without a route resolution: the resolver of a nested estimator handle refuses it in words
#: (capi/mojolearn_core_capi.mojo `_c_named`), and a GPU library's C entries compare it once per call to forward a
#: CPU state's call to the CPU column's library (core/column_forward.mojo `column_forward_owned`). `member_state_at`
#: itself does not compare it.
comptime MEMBER_STATE_LIBRARY = (MEMBER_ROUTE_DEVICE * 4 + MEMBER_ROUTE_VENDOR) * 2 + MEMBER_ROUTE_MODE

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
    # ABI 9 (lane P3-W1): the library that made the state (MEMBER_STATE_LIBRARY of its mint); STATES THAT HOLD OTHER
    # STATES (docs/plans/C_LIBRARY_NN_SURFACE.md 3.3): `holders` the states that keep this one alive
    # (`member_state_hold` / `_unhold`), `free_pending` a free that waits for the last holder (`live` is then False,
    # so every later call is refused in a freed handle's words, at no cost to `member_state_at`)
    var library: Int
    var holders: Int
    var free_pending: Bool
    # lane w776: several states of one loaded file name this one, as the saved ones named one object
    # (core/member_state_table.mojo `member_state_mark_shared`): each of them holds it, and a write through one of them
    # reaches the others (it is never copied for the writer, as a state a clone holds is)
    var shared: Bool
    # interface version 13 (lane wire-core; docs/plans/C_LIBRARY_NN_SURFACE.md 3.3): the handles THIS state holds (a
    # Program its session, a decode session its block and state, a C53 "keep" param's state): each was held once when
    # this state was minted (`member_state_keep`) and is let go once when this state is released (`member_state_release`)
    var held: List[Int]
    # lane wiring-core (coordinator's rule: no adapter shifts an index): THE INDEX BASE of this state's position
    # outputs (0, the core's; 1 for a 1-based language: Julia, R), set once by mojolearn_estimator_index_base and added
    # by the core where it writes an attribute, method output or RESULT field the schema marks "positions"
    var index_base: Int
    # lane dev-cpu-audit (wave 6 decision 5, lane lock-core's design): the process lock's address, resolved once at
    # mint (core/process_lock.mojo); every C call naming the state holds it unless its live mask carries GIL_FREE
    var process_lock: Int
    # lane core10 (wave 6 item 5, TWO-STATE CALLS; core/process_lock.mojo): this SLOT's own core lock (the process lock's
    # record: owner, depth, mutex), built at the slot's first mint and kept for the slot's life (its buffer never
    # moves; a later state of the slot reuses it), and its address. Taken instead of the process lock by a call of a
    # MEMBER_STATE_LOCKED kind, and by a two-state call that names this state
    var state_lock_words: List[Int64]
    var state_lock: Int
    # lane w520-d2a: this slot's C handle while live (set at its mint; 0 released): the estimator's `devices` drivers
    # find the state they run from the entry the fit was handed (core/member_devices.mojo) and key their device twins by
    # the handle (core/par_twin_cache.mojo), with no table lookup
    var handle: Int

    def __init__(out self):
        self.handle = 0
        self.index_base = 0
        self.process_lock = 0
        self.state_lock_words = List[Int64]()
        self.state_lock = 0
        self.generation = 0
        self.live = False
        self.family = -1
        self.state = 0
        self.plan = MemberPlan()
        self.record = MemberSchemaRecord()
        self.library = -1
        self.holders = 0
        self.free_pending = False
        self.shared = False
        self.held = List[Int]()


struct MemberStateTable(Defaultable, Movable):
    var lock: List[Int64]
    var chunks: List[List[MemberStateEntry]]
    var addresses: List[Int]
    var free: List[Int]
    var count: Int
    # one word, 0 until a RandomStream is first given for a seed parameter in this process (core/seed_stream.mojo
    # `seed_value_of`, core/member_state_table.mojo `member_state_streams_seen`): every seed step is skipped before it
    var streams: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION); `addresses` is sized
        # here once and never grows, so a reader may index it with no lock
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.chunks = List[List[MemberStateEntry]]()
        self.addresses = List[Int](length=_CHUNKS, fill=0)
        self.free = List[Int]()
        self.count = 0
        self.streams = List[Int64](length=1, fill=Int64(0))


# V2 (lane CAPI-STATE): MemberStateEntry gained `record`; a new name, so no library built with the V1 entry layout
# ever shares this table. V3 (lane P3-W1, ABI 9): MemberSchemaRecord grew (lane R1's pass-3 fields and lane
# RECONCILE's `nested_*`) and the entry gained `library`, `holders`, `free_pending`: a new name again, so a V2 library
# loaded in the same process never reads a V3 entry
# V4 (lane fix-slots, 2026-12-06): MemberSchemaRecord grew again (lane W1C-CORE: `fitted`, `copied`, the keyword,
# call-scoped and save stores, `aux_eval_x`, `call_stage_unfitted`, `y_raw`); name and version move together
# V5 (lane SFIX-CORE, 2026-12-06): the record keeps the fitted shape across a save / restore; name and version move together
# V6 (lane W2-CORE, 2026-12-06): MemberSchemaRecord changed (`call_stage_unfitted` gone, `lent_to` added) and SchemaValue
# grew (the lent form's three words); name and version move together
# V7 (lanes LENT and AUDIT-W2-CORE, 2026-12-06): the record and value layouts changed again (lent views, plan words).
# V8 (lane wire-core, 2026-12-07, interface version 13): the entry gained `held`; SchemaNested gained `state`; name and
# version move together
# V9 (lane wire-core2, 2026-12-07): MemberSchemaRecord gained `fit_epoch` (lane p1b2 W8), SchemaAttribute
# `state_blocks` / `none_negative` (lack-a3), SchemaValue's DICT text items (nn3b W1); name and version move together
# V10 (lane wire-core3, 2026-12-07): MemberSchemaRecord gained `kept_arrays` (a keep:false copied array, one shared copy)
# V11 (lane parity-large-a, 2026-12-08): MemberLabels gained `sorted_words` / `order` (classes in a given order) and
# MemberSchemaRecord gained `cv_spec` (a TargetEncoder's splitter spec, copied at construction); name and version move
# together
# V12 (lane wiring-core, 2026-12-08): the entry gained `index_base`; name and version move together
# V13 (merges of 2026-12-09: lanes doors-device, doors-meta, runtime-decisions and their audits changed the record /
# plan layouts the entry holds); name and version move together
comptime _TABLE = SharedSlot[MemberStateTable, "MojolearnMemberStateTableV32", 32]  # V32 (lane w1185: MemberSchemaRecord gained `reads` and `door`); V31 (2026-12-29: MemberSchemaRecord gained `coef_sparse`, lane w1107); V30 (2026-12-28: MemberSchemaRecord gained `dense_copy_told`, lane w1092c); V29 (2026-12-28: a splitter spec the record holds lost `sabotage`); V27(2026-12-23: the entry gained `shared`, lane w776); V26 (2026-12-22: MemberPlan gained log_proba_op / _query / _dtype, lane w695b); V25 (2026-12-22: SchemaValue gained the text-column view, lane w663: name and version move together); V24 (2026-12-22: the record gained `devices`, resolved once at construction); V23: MemberSchemaRecord gained `seeds` and `seed_runs`, the table `streams` (2026-12-16: a RandomStream given as a seed); V22: MemberSchemaRecord gained `made_as` (2026-12-15: the class whose construction made another class's state, HostForest); V21: MemberSchemaRecord gained `set_keys` (lane w66-py99, 2026-12-14: the values a set_params changed on a fitted state since its last fit); V20: MemberPlan.cw_given became MemberCwGiven (lane core-owed-f); V19: the layout moved in the 2026-12-11 evening lanes (class-weight plan, labels; check_hand_numbers); V18: the layout moved in lane core12 (check_hand_numbers); V17: the entry gained `state_lock_words` / `state_lock` (lane core10, 2026-12-09); V16: the entry gained `process_lock` (lane dev-cpu-audit, 2026-12-09); V15: the layout moved in the closing adapter pass (thin5 lanes; check_hand_numbers); V14: MemberPlan gained call_options, cw_given and the lent words (lane nested-meta, 2026-12-09)
comptime MemberStatePtr = MutPointer[MemberStateEntry, MutUntrackedOrigin]


def _refused(family: Int, handle: Int) -> Error:
    return Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live "
        + member_family_name(family) + " state")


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
    var base = table[].addresses.unsafe_ptr()[unsafe_offset=index // _CHUNK]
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
    var base = table[].addresses.unsafe_ptr()[unsafe_offset=index // _CHUNK]
    if base == 0:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    var entry = MemberStatePtr(unsafe_from_address=base + (index % _CHUNK) * size_of[MemberStateEntry]())
    if not entry[].live or entry[].generation != generation:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    return entry


# lane w713: the two below moved word for word out of core/member_state_table.mojo, which imports them back


def _entry_address(handle: Int) raises -> Int:
    """The address of `handle`'s entry whether live or free-pending (its generation checked); 0 when none. The caller
    holds the table's lock (the chunk words never move, as `member_state_at` reads them)."""
    if handle <= 0:
        return 0
    var index = handle % _INDEX_SPAN - 1
    var generation = handle // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        return 0
    var table = _TABLE.get_or_create_ptr()
    var base = table[].addresses.unsafe_ptr()[unsafe_offset=index // _CHUNK]
    if base == 0:
        return 0
    var address = base + (index % _CHUNK) * size_of[MemberStateEntry]()
    var entry = MemberStatePtr(unsafe_from_address=address)
    if entry[].generation != generation or not (entry[].live or entry[].free_pending):
        return 0
    return address


def member_state_find_held(handle: Int) raises -> MemberStatePtr:
    """`member_state_find`, and also a state whose free was DEFERRED because another state holds it (lane wire6: a
    conformal class or explainer holds the CALLER's nested estimator, as the old Python object kept a reference, so its
    record's values still name a state the C caller has freed). Read only through a holder's record values (get_params
    / set_params / clone of the holder); a live state pays nothing more than `member_state_find`. Refused in the same
    words when the state is neither live nor held."""
    try:
        return member_state_find(handle)
    except:
        pass
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    var address = 0
    shared_slot_lock(lock)
    try:
        address = _entry_address(handle)
    finally:
        shared_slot_unlock(lock)
    if address == 0:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")
    return MemberStatePtr(unsafe_from_address=address)
