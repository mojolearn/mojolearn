# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE C STATES' TABLE (lane PASS2-WIRE, 2026-12-06; the design of ~/mojolearn-evidence/briefs-20261205/afam2-d-RESULT.md
section 2 D2): every member state the C library makes, kept with the ROUTE it was made on, so the route is resolved
ONCE, at the state's construction (core/member_route_resolve.mojo `member_route`, with the estimator's kind), and every
later C call of the state reads it back in constant time: no lock, no scan, no route resolution, no metadata call.

  member_state_mint(plan, state)     once per construction (locked): the C handle of a new state
  member_state_at(family, handle)    every C call of a state (NO lock): the entry, its plan and the member's state word
  member_state_release(handle)       once per free (locked)
  member_state_find(handle)          a handle of ANY family (a nested estimator's; NO lock)
  member_state_hold / _unhold        ABI 9: a state that keeps another alive (once at its construction / free)
  member_state_defer_free(handle)    ABI 9: the C free of a held state waits for its last holder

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

THE STORE: one process-wide named slot (`MojolearnMemberStateTableV27`, core/shared_slot.mojo) of fixed chunks of 256
entries that never move (the member stores' form: hdbscan/hdbscan_member.mojo "a process-wide store of fixed chunks"),
found through `addresses`, a list of _CHUNKS chunk addresses sized once at creation and never grown, so a reader takes
no lock: the slot index picks the chunk word, the entry is compared by generation and family. One lock word, taken
only by mint and release. Using a state concurrently with its free stays the caller's contract, as before.

SECOND BINARY: only the C library imports this file (capi/mojolearn_core_capi.mojo). Two C libraries loaded in one
process (a CPU and a GPU column) share the slot by name, with the same source and layout (the layout word stops the
process otherwise); an entry holds the plan of the library that made it and its `library` word. A GPU library that
is handed a state the CPU column's library made (device='cpu') forwards the WHOLE C call to that library
(core/column_forward.mojo; the C root compares `library` once per call), so a state's member code only ever runs in
the library that compiled it: no library reads another library's member state words.

Cost: mint and release are one locked append / free-list operation each; `member_state_at` is one named-slot fetch
(the runtime's hash of the name, as every member store's accessor) and four integer compares, and it is the only
lookup a C call of a state makes. Serial by nature (one state per call).
"""
from std.sys.info import size_of
from std.atomic import Atomic, Ordering  # `member_state_streams_seen` / `_note`
from core.member_abi import MemberPlan, MemberCall, member_call, MEMBER_OP_FREE
from core.member_schema_state import MemberSchemaRecord
from core.member_devices import member_devices_resolve  # lane w520-d2a: `devices` resolved once per mint
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_families import MEMBER_FAMILY_NN_OPTIM  # lane w600a: `member_state_held_into`
from core.process_lock import process_lock_at
from core.process_lock import state_lock_init, STATE_LOCK_WORDS  # lane core10 (item 5): each slot's own lock
from core.process_lock import ProcessLockHold, PROCESS_LOCK_STATE_LOCKED  # lane core-audit2: member_state_locks_add

# lane w58-finish (2026-12-13): the entry and table structs, the process slot (`_TABLE`), this library's word and the
# two lock-free lookups (`member_state_at`, `member_state_find`) moved word for word to the leaf
# core/member_state_entry.mojo, so a module that only reads a state it is handed compiles none of the writers below
# nor core/process_lock.mojo; imported back, so this file's own uses and every importer of this module find the
# names where they did
from core.member_state_entry import (
    MEMBER_STATE_LIBRARY, MemberStateEntry, MemberStateTable, MemberStatePtr, _TABLE, _CHUNK, _CHUNKS, _INDEX_SPAN,
    member_state_at, member_state_find,
)
# lane w713: the lookup of a state another state holds (a bound optimizer's freed model) with the entry's address, the
# same way: training/module_live_params.mojo reads it and compiles none of the writers below
from core.member_state_entry import member_state_find_held, _entry_address


def member_state_mint(var plan: MemberPlan, state: Int, var record: MemberSchemaRecord) raises -> Int:
    """Keep `plan`, the member's `state` word and its `record` in a free slot and return its C handle. Once per
    construction."""
    # lane w520-d2a: the estimator's `devices` resolved ONCE here, for every state that enters the table (a construction,
    # a clone, a load, a waiting set_params), so no fit or call scans its named values for it (core/member_devices.mojo;
    # a refusal of nested devices raises before any slot is taken). A state not made by name pays one compare
    member_devices_resolve(record)
    var table = _TABLE.get_or_create_ptr()
    var plock = process_lock_at()  # once per construction, outside the table's lock (one named-slot fetch)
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
        entry[].library = MEMBER_STATE_LIBRARY
        entry[].holders = 0
        entry[].free_pending = False
        entry[].shared = False
        entry[].held = List[Int]()
        entry[].index_base = 0  # lane wiring-core: positions count from 0 until the adapter says 1
        entry[].process_lock = plock
        if len(entry[].state_lock_words) == 0:
            # lane core10 (item 5): the slot's own lock, once per slot (a reused slot keeps it), under the table lock
            entry[].state_lock_words = List[Int64](length=STATE_LOCK_WORDS, fill=Int64(0))
            state_lock_init(entry[].state_lock_words)
            entry[].state_lock = Int(entry[].state_lock_words.unsafe_ptr())
        entry[].live = True
        entry[].handle = entry[].generation * _INDEX_SPAN + index + 1
        return entry[].handle
    finally:
        shared_slot_unlock(lock)


def member_state_locks_add(var named: List[Int], mut lock: ProcessLockHold):
    """THE STATE LOCKS OF A CALL NAMING SEVERAL STATES (lane core10, wave 6 item 5; core/process_lock.mojo "TWO-STATE
    CALLS"): after `lock` took the process lock, the own lock of every named live state of a MEMBER_STATE_LOCKED kind,
    in ASCENDING handle order (one order for every caller: no deadlock), each once (a handle named twice is one take).
    A stale or made-up handle takes nothing (the values' decode refuses it in its words). Lane core-audit2: moved here
    unchanged from the C root's `_add_state_locks` so a native check runs the one body. Once per such call: an
    insertion sort of a few handles and a lookup each."""
    for i in range(1, len(named)):  # small-loop(the named handles: ascending, insertion order of a few)
        var v = named[i]
        var j = i - 1
        while j >= 0 and named[j] > v:  # small-loop(one handle moved into place)
            named[j + 1] = named[j]
            j -= 1
        named[j + 1] = v
    for i in range(len(named)):  # small-loop(the named states, ascending)
        if named[i] <= 0 or (i > 0 and named[i] == named[i - 1]):
            continue
        try:
            var other = member_state_find(named[i])
            if (other[].record.mask & PROCESS_LOCK_STATE_LOCKED) != 0:
                lock.add_state(other[].state_lock)
        except:
            pass  # (a stale or made-up handle: the values' decode refuses it in its words)


def _held_of_optimizer(entry: MemberStatePtr, mut named: List[Int]):
    """The states an NN_OPTIM state holds (an optimizer's `module`, C53 "keep": its model), appended to `named` under
    the table's lock (its `held` list is written there). One family compare for every other state. Never raises."""
    if entry[].family != MEMBER_FAMILY_NN_OPTIM:
        return
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        for k in range(len(entry[].held)):  # small-loop(the models one optimizer holds: one)
            named.append(entry[].held[k])
        shared_slot_unlock(lock)
    except:
        pass


def member_state_held_into(entry: MemberStatePtr, mut named: List[Int]):
    """THE STATES A CALL READS THROUGH A HELD HANDLE (lane w600a, 2026-12-22; core/process_lock.mojo "TWO-STATE CALLS"):
    an optimizer bound to a Sequential's own parameters (training/module_live_params.mojo) reads and writes that
    model's storage in every step, so its calls lock the model as a call NAMING it would: the C root appends the held
    models of the receiver and of every named optimizer (GradScaler.step(optimizer, ...)) to `named` before it takes
    the locks (capi `_call_locks`: the process lock, then the state locks in ascending handle order, then the
    member's device-work lock). Two optimizers over one model, or one optimizer and the model's own fit, are therefore
    serialised on the model's lock in one order, and nothing waits for a state lock under the device-work lock. One
    family compare per state for every other call (the receiver and the few named states); never raises."""
    var first = len(named)
    _held_of_optimizer(entry, named)
    for i in range(first):  # small-loop(the call's named states: one or two)
        try:
            _held_of_optimizer(member_state_find(named[i]), named)
        except:
            pass  # (a stale or made-up handle: the values' decode refuses it in its words)


def member_state_swap(a: Int, b: Int) raises:
    """Lane dev-cpu-audit (set_params(device=...) / numeric_mode moving a state to another library of the process,
    capi root `_set_params_moved`): exchange what live handles `a` and `b` HOLD (family, member state word, plan,
    record, making library, the handles it holds) and keep what names each HANDLE (generation, liveness, its holders,
    a deferred free, its index base, the process lock's address). After it, the caller's handle `a` is the state the
    other library made and `b` holds the old one, which its caller frees. Once per such set_params, under the table's
    lock."""
    var ea = member_state_find(a)
    var eb = member_state_find(b)
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    swap(ea[].family, eb[].family)
    swap(ea[].state, eb[].state)
    swap(ea[].plan, eb[].plan)
    swap(ea[].record, eb[].record)
    swap(ea[].library, eb[].library)
    swap(ea[].held, eb[].held)
    shared_slot_unlock(lock)


def member_state_release(handle: Int):
    """Forget `handle`'s entry (its plan and its record) and free its slot for a later mint. Never raises; a handle
    that is not live is left alone. Once per free. Interface version 13 (lane wire-core): the states it held are let go
    (`_let_go`, an iterative walk: no recursion between this and `member_state_unhold`, AGENTS.md part 6)."""
    _let_go(_release_entry(handle))


def _release_entry(handle: Int) -> List[Int]:
    """`member_state_release`'s body: the entry forgotten and its slot freed; answers the handles it held (empty: none).
    Never raises."""
    var let_go = List[Int]()
    if handle <= 0:
        return let_go^
    var index = handle % _INDEX_SPAN - 1
    var generation = handle // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        return let_go^
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        var base = table[].addresses.unsafe_ptr()[index // _CHUNK]
        if base != 0:
            var entry = MemberStatePtr(unsafe_from_address=base + (index % _CHUNK) * size_of[MemberStateEntry]())
            if (entry[].live or entry[].free_pending) and entry[].generation == generation:
                entry[].live = False
                entry[].free_pending = False
                entry[].holders = 0
                entry[].state = 0
                entry[].handle = 0
                entry[].plan = MemberPlan()
                entry[].record = MemberSchemaRecord()  # its lists go with the state
                swap(let_go, entry[].held)  # the states it held: let go below, outside the lock
                table[].free.append(index)
        shared_slot_unlock(lock)
    except:
        pass
    return let_go^


def _let_go(var work: List[Int]):
    """Interface version 13 (lane wire-core): each handle in `work` loses one holder, outside the table's lock; a
    free-pending state whose last holder went is freed now (its member's FREE, its entry released) and the states IT
    held join the walk. Iterative (a work list), so a chain (a Program holding a session held by ...) never recurses.
    A state that held none: one length test. Never raises."""
    while len(work) > 0:  # small-loop(the states a freed state held, and theirs: a short chain)
        var handle = work.pop()
        var step = _unhold_step(handle)
        if not step.free_now:
            continue
        var more = _free_step(handle, step)
        for k in range(len(more)):  # small-loop(the handles one state holds: one to three)
            work.append(more[k])


def _free_step(handle: Int, step: _Unhold) -> List[Int]:
    """A held state whose last holder went (`step.free_now`): its member's FREE (outside the lock), its entry released;
    answers the handles IT held (empty: none). Never raises."""
    try:
        var call = MemberCall(step.plan.route, step.state)
        _ = member_call(step.plan.member, MEMBER_OP_FREE, call)
    except:
        pass  # the holder's free goes on; the member's refusal has no caller to reach
    return _release_entry(handle)


struct _Unhold(Movable):
    """One holder let go: whether the held state is to be freed now, and its plan and member state word."""
    var free_now: Bool
    var plan: MemberPlan
    var state: Int

    def __init__(out self):
        self.free_now = False
        self.plan = MemberPlan()
        self.state = 0


def member_state_keep(handle: Int, held: Int) raises:
    """State `handle` HOLDS state `held` (interface version 13; C_LIBRARY_NN_SURFACE.md 3.3): `held` gains a holder
    (refused in words when it is not live) and is remembered in `handle`'s entry, so `handle`'s release lets it go once.
    Once per held state, when the holding state is minted (a "state" output's "holds", a C53 "keep" param)."""
    member_state_hold(held)
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    var kept = False
    shared_slot_lock(lock)
    try:
        var address = _entry_address(handle)
        if address != 0:
            var entry = MemberStatePtr(unsafe_from_address=address)
            if entry[].live:
                entry[].held.append(held)
                kept = True
    finally:
        shared_slot_unlock(lock)
    if not kept:
        member_state_unhold(held)
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")


# ---- STATES THAT HOLD OTHER STATES (ABI 9, lane P3-W1; docs/plans/C_LIBRARY_NN_SURFACE.md 3.3, its SHARED NEED 4)
#
# A state that keeps another state alive (a decode session its block, a GenerationStream its model, a TokenBatches its
# corpus: the wave-2 neural / LM members) calls `member_state_hold(handle)` ONCE at its own construction and
# `member_state_unhold(handle)` ONCE at its own free. A C free of a held state (`member_state_defer_free`, from
# `mojolearn_member_free`) marks it free-pending: `live` False at once (every later call is refused in a freed
# handle's words, `member_state_at` unchanged), and the member's FREE and the slot's release run when the last holder
# lets go. In a garbage-collected adapter finalizers run in any order, so the core decides when a held state goes.
# A META state holds none (its nested estimators are CLONES: spec 3.3, the caller may free them at once).
# Cost: one locked update at a holder's construction and one at its free; nothing per call.


def _has_int(items: List[Int], value: Int) -> Bool:
    for k in range(len(items)):  # small-loop(the handles one state holds: one to three)
        if items[k] == value:
            return True
    return False


def member_state_hold_set(entry: MemberStatePtr, want: List[Int]):
    """Lane wire6: the states `entry` HOLDS become exactly `want` (a conformal class's / explainer's CALLER estimators,
    which its record names: core/member_host_params.mojo `member_host_caller_handles`): each new one held (one that is
    no longer live is skipped: there is nothing left to keep alive, and the record's reads then refuse it in words),
    each no longer named let go (`member_state_unhold`: freed now when its C caller already freed it). Nothing changes
    when the two agree (one short compare). Once per construction, set_params or waiting replacement of such a state;
    never raises."""
    try:
        _hold_set(entry, want)
    except:
        pass


def _hold_set(entry: MemberStatePtr, want: List[Int]) raises:
    var have = List[Int]()
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    have = entry[].held.copy()
    shared_slot_unlock(lock)
    var same = len(have) == len(want)
    if same:
        for k in range(len(want)):  # small-loop(the held handles: one to three)
            if have[k] != want[k]:
                same = False
                break
    if same:
        return
    for k in range(len(want)):  # small-loop(the handles to hold: one to three)
        if _has_int(have, want[k]):
            continue
        # lane audit-late-a: a caller estimator whose C free is DEFERRED (free-pending, still held by another holder:
        # the original conformal state when THIS one is its clone) is held too, so it outlives both holders as the
        # Python reference did; one gone for good (no holder left) is skipped
        if not _hold_alive(lock, want[k]):
            continue
        shared_slot_lock(lock)
        entry[].held.append(want[k])
        shared_slot_unlock(lock)
    for k in range(len(have)):  # small-loop(the handles held before: one to three)
        if _has_int(want, have[k]):
            continue
        shared_slot_lock(lock)
        for j in range(len(entry[].held)):  # small-loop(the handles the state holds)
            if entry[].held[j] == have[k]:
                _ = entry[].held.pop(j)
                break
        shared_slot_unlock(lock)
        member_state_unhold(have[k])


def _hold_alive(lock: MutPointer[Int64, MutUntrackedOrigin], handle: Int) -> Bool:
    """One more holder of `handle` when it is live, or free-pending while another state still holds it (its slot is
    kept until the last holder goes, so one more holder only delays that); False otherwise (nothing held). Lane
    audit-late-a, for `_hold_set` only: `member_state_hold` keeps refusing a free-pending state for every other
    holder. One locked update."""
    var held = False
    shared_slot_lock(lock)
    try:
        var address = _entry_address(handle)
        if address != 0:
            var entry = MemberStatePtr(unsafe_from_address=address)
            if entry[].live or (entry[].free_pending and entry[].holders > 0):
                entry[].holders += 1
                held = True
    except:
        held = False
    shared_slot_unlock(lock)
    return held


def member_state_streams_seen() -> Bool:
    """Whether a RandomStream was ever given for a seed parameter in this process (`member_state_streams_note`): the one
    test every fit, call, mint and set_params pays for the seed steps (core/seed_stream.mojo) while none was. One
    named-slot fetch and one acquire load; True when the table cannot be read (the steps then run as they would)."""
    try:
        var table = _TABLE.get_or_create_ptr()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].streams.unsafe_ptr())
        return Atomic.load[ordering=Ordering.ACQUIRE](word) != 0
    except:
        return True


def member_state_streams_note():
    """A RandomStream is given for a seed parameter (core/seed_stream.mojo `seed_value_of`): `member_state_streams_seen`
    answers True from now on in this process. Never raises."""
    try:
        var table = _TABLE.get_or_create_ptr()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].streams.unsafe_ptr())
        Atomic.store[ordering=Ordering.RELEASE](word, Int64(1))
    except:
        pass


def member_state_hold_held(handle: Int) -> Bool:
    """One more holder of a live state, or of one its caller freed while another state holds it (`_hold_alive`); the
    caller lets go with `member_state_unhold`. False: nothing to hold. Never raises. For a fit that puts another state in
    a named one's place and back (core/member_state_ops.mojo `member_seed_begin`)."""
    if handle <= 0:
        return False
    try:
        var table = _TABLE.get_or_create_ptr()
        return _hold_alive(rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr()), handle)
    except:
        return False


def member_state_hold_more(entry: MemberStatePtr, want: List[Int]):
    """`entry` also HOLDS each state of `want` it does not hold yet (the streams its seed parameters name,
    core/seed_stream.mojo `seed_handles`), let go with the rest at its release; what it held stays held. A state that is
    gone is skipped: the draw refuses it in words. Never raises. Nothing for an empty `want`."""
    if len(want) == 0:
        return
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        for k in range(len(want)):  # small-loop(the streams one state names: one to a few)
            shared_slot_lock(lock)
            var have = _has_int(entry[].held, want[k])
            shared_slot_unlock(lock)
            if have or not _hold_alive(lock, want[k]):
                continue
            shared_slot_lock(lock)
            entry[].held.append(want[k])
            shared_slot_unlock(lock)
    except:
        pass


def member_state_keep_owned(handle: Int, held: Int) raises:
    """State `handle` holds AND OWNS state `held` (lane wire-core2: a CAUSAL state's own copies of its nested models):
    `member_state_keep`, then `held` is marked free-pending while it stays live, so the holder's release (the last
    holder) frees it, and until then its handle resolves (a clone of the holder copies it again). Once per owned
    state, at the holder's construction."""
    member_state_keep(handle, held)
    member_state_mark_owned(held)


def member_state_mark_owned(held: Int):
    """The second half of `member_state_keep_owned` (lane w50-core: one body for it and for a holder that has its entry
    but not its handle, core/member_state_ops.mojo `member_state_hold_callers`): `held`, already held, is marked
    free-pending while it stays live, so its last holder's release frees it. Never raises; a handle that is neither live
    nor pending is left alone. One locked update, once per owned state."""
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var address = _entry_address(held)
            if address != 0:
                MemberStatePtr(unsafe_from_address=address)[].free_pending = True
        finally:
            shared_slot_unlock(lock)
    except:
        pass


def member_state_orphaned(handle: Int) -> Bool:
    """Whether `handle` is a live state marked owned (`member_state_mark_owned`) that no state holds yet (lane
    w60a-live-state): a nested state a LOAD made and kept for the meta-estimator it is making
    (core/member_meta_archive.mojo `_construct`), which that state holds once it is minted (`meta_children_adopt`) or
    which is freed with the made state on a refusal (`_free_made`). Every other owned state is held before it is marked,
    so it never answers True, but one several states of a loaded file name (`member_state_mark_shared`, lane w776): each
    of them holds it at its mint. One locked read; once per nested handle of a META's mint. Never raises."""
    var orphan = False
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var address = _entry_address(handle)
            if address != 0:
                var entry = MemberStatePtr(unsafe_from_address=address)
                orphan = entry[].live and entry[].free_pending and (entry[].holders == 0 or entry[].shared)
        finally:
            shared_slot_unlock(lock)
    except:
        orphan = False
    return orphan


def member_state_mark_shared(handle: Int) raises:
    """Several states of the file being loaded name live state `handle`, as the saved states named one object (lane w776;
    core/member_meta_archive.mojo ONE OBJECT NAMED TWICE): each holds it at its mint (`member_state_orphaned`), its last
    holder's release frees it, and a write through one of them reaches the others. A state that is not live is refused in
    words. One locked update, once per reference after the first."""
    var entry = member_state_find(handle)
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    entry[].shared = True
    shared_slot_unlock(lock)


def member_state_shared_held(handle: Int) -> Bool:
    """Whether live state `handle` is marked shared and a state holds it (lane w776: a load that lets it go leaves it to
    its holders). One locked read. Never raises."""
    var held = False
    try:
        var entry = member_state_find(handle)
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        held = entry[].shared and entry[].holders > 0
        shared_slot_unlock(lock)
    except:
        held = False
    return held


def member_state_holders_of(handle: Int) -> List[Int]:
    """The live states that hold `handle`, each once (lane w776). One scan of the table under its lock: only for a write to
    a state marked shared (core/member_state_ops.mojo `member_state_shared_written`). Never raises."""
    var out = List[Int]()
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        for c in range(len(table[].chunks)):  # small-loop(the table's chunks)
            for i in range(len(table[].chunks[c])):  # small-loop(one chunk's cells, once per such write)
                ref cell = table[].chunks[c][i]
                if cell.live and _has_int(cell.held, handle):
                    out.append(cell.handle)
        shared_slot_unlock(lock)
    except:
        pass
    return out^


def member_state_owns(entry: MemberStatePtr, handle: Int) -> Bool:
    """Whether the state at `entry` HOLDS AND OWNS `handle` (lane w50-core): `handle` is among the states it holds and
    is a live state marked free-pending (`member_state_mark_owned`; a caller's held state whose C free was deferred is
    not live). One locked scan of the few held handles; once per nested handle of a construction or set_params."""
    var owns = False
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            if _has_int(entry[].held, handle):
                var address = _entry_address(handle)
                if address != 0:
                    var held = MemberStatePtr(unsafe_from_address=address)
                    owns = held[].live and held[].free_pending
        finally:
            shared_slot_unlock(lock)
    except:
        owns = False
    return owns


def member_state_hold(handle: Int) raises:
    """One more state keeps `handle` alive (a live state of any family; refused in words otherwise). Once per holder,
    at its construction."""
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    var held = False
    shared_slot_lock(lock)
    try:
        var address = _entry_address(handle)
        if address != 0:
            var entry = MemberStatePtr(unsafe_from_address=address)
            if entry[].live:
                entry[].holders += 1
                held = True
    finally:
        shared_slot_unlock(lock)
    if not held:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state")


def member_state_unhold(handle: Int):
    """A holder of `handle` lets go (once per holder, at its free). When it was the last holder of a state whose free
    was asked (`member_state_defer_free`), the member's FREE runs now (outside the lock) and the slot is released.
    Never raises (a holder's free must not fail on its held state); a handle that is not held is left alone.
    Interface version 13 (lane wire-core): one walk with the release (`_let_go`), so the states a freed state held go
    too, without recursion. Lane audit-wire: the first step runs without the work list (a holder letting go of a state
    that stays live, or is freed holding nothing, allocates nothing, as before interface version 13)."""
    var step = _unhold_step(handle)
    if not step.free_now:
        return
    var more = _free_step(handle, step)
    if len(more) > 0:
        _let_go(more^)


def _unhold_step(handle: Int) -> _Unhold:
    """One holder of `handle` let go under the table's lock: whether it is now to be freed (its last holder went and its
    free was asked), with its plan and member state word. Never raises."""
    var step = _Unhold()
    try:
        var table = _TABLE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var address = _entry_address(handle)
            if address != 0:
                var entry = MemberStatePtr(unsafe_from_address=address)
                if entry[].holders > 0:
                    entry[].holders -= 1
                    if entry[].holders == 0 and entry[].free_pending:
                        step.free_now = True
                        step.plan = entry[].plan.copy()
                        step.state = entry[].state
        finally:
            shared_slot_unlock(lock)
    except:
        step.free_now = False
    return step^


def member_state_defer_free(handle: Int) raises -> Bool:
    """The C free of `handle` (`mojolearn_member_free`, before it calls the member's FREE): True when the state is
    held by another state, so its free is DEFERRED (marked free-pending, its handle refused from now on; the last
    `member_state_unhold` frees it); False when the caller frees it now (no holder: one compare under the lock)."""
    var table = _TABLE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](table[].lock.unsafe_ptr())
    var deferred = False
    shared_slot_lock(lock)
    try:
        var address = _entry_address(handle)
        if address != 0:
            var entry = MemberStatePtr(unsafe_from_address=address)
            if entry[].live and entry[].holders > 0:
                entry[].live = False
                entry[].free_pending = True
                deferred = True
    finally:
        shared_slot_unlock(lock)
    return deferred
