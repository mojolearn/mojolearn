# SPDX-License-Identifier: Apache-2.0
"""THE CALLER-HELD RESIDENT SCOPE OF THE C LIBRARY (lane doors-device, 2026-12-09; P1 of
~/mojolearn-evidence/briefs-20261209/deleted-doors-audit-RESULT.md).

WHAT IT RESTORES. The old Python package's `with mojolearn._arena_io.resident():` (git show
e8b04101e1^:bindings/mojolearn/_arena_io.py) kept a GPU call's big inputs on the device ACROSS public calls: every
fit, predict, score, search, cross-validation, Stacking / CalibratedClassifierCV fold and metric in the block
uploaded each input buffer ONCE, keyed by the buffer's identity, and the block's end freed every device copy. It was
a measured speed path (AGENTS.md "When a removal needs a measurement"), and the core still carries every member's
resident route (core/arena_cache_run.mojo `arena_scope_store_put` and its callers: the META kinds, the search RUN,
KMeans, the neighbors, forests, density, manifold, mixture, spectral and hierarchy members). The C library opened no
scope, so `MemberCall.scope` was always MEMBER_SCOPE_NONE through C and those routes were unreachable.

THE SCOPE, PER CALLING THREAD. `resident_open(min_words)` makes a scope state (core/arena_cache_run.mojo
`arena_scope_new`) the CALLING THREAD's active scope and answers its handle word; a second open on the same thread
nests (the same handle; the outermost's copies are shared, as the old block nested). `resident_close(handle)` on the
same thread ends one level; the outermost close frees every device copy (`arena_scope_close`) and the state. A
thread with no open scope runs exactly as before. Mojo has no thread-local storage, so the table lives in ONE
process-wide slot keyed by the thread's `pthread_self` word (the pattern of capi/capi_error.mojo). A caller whose
language moves its tasks between OS threads between two C calls (Go) pins the task to its thread for the block
(runtime.LockOSThread); the adapters' docs say so.

THE OFFER (`resident_offer`, once per public member call, right before the member's own FIT or call, after the
core's casts: core/member_host_door.mojo `_fit_steps` and `_apply`). With an active scope on the calling thread, the
call's X (dense row-major float32 on the host), y and sample weights (dense float32, or int32 class codes for y) at
or above the scope's floor are offered to the member: `call.scope` the handle and `call.pin` / `call.y_pin` /
`call.weights_pin` the lent token RESIDENT_LENT_PIN (THE PIN RULE of core/member_abi.mojo: an opaque nonzero word;
a C caller has no object reference to pin, and the close's returned pins are dropped). A member with
MEMBER_CAN_SCOPE then finds the buffer in the scope's cache (no upload) or puts it once. A call with no scope, a
member that reads no scope, a view below the floor, a device-home or strided view: nothing changes.

THE STAMP (why the old pin is replaced by a content check). The old cache held a reference to the caller's array, so
its address could not be reused while the entry lived. A C caller lends memory for one call only, and an adapter's
temporaries (or the core's own cast buffers) are freed and their addresses reused: a later buffer at the same address
and length would have hit the old device copy. So every offered buffer is STAMPED (`resident_stamp`: a 64-bit
position-dependent mix of its 4-byte words, chunks across the host's cores, a fixed chunk size so the stamp never
depends on the core count) and the stamp is kept per (thread scope, address). A buffer whose length or stamp differs
from the one recorded for its address has every device copy put from that address dropped first
(`arena_scope_release_address`), so the member uploads the new words. Same words: the device copy holds exactly
those words, so the answer is the same bits with and without the scope (verify lanes identity.resident-scope.*,
`same_as` their scope-less twins). Cost: one parallel read of each offered buffer per public call, paid only inside
an open scope (a host memory read, cheaper than the bus copy it replaces), and one atomic load per public call
outside every scope (`arena_scopes_live`). Nothing is added inside a member's loop.

Serial by nature: the table is a handful of threads' rows behind one lock word; the stamp splits across the cores.
"""
from std.collections import Dict
from std.ffi import external_call
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.arena_cache_run import (
    arena_scope_new, arena_scope_close, arena_scope_finalize, arena_scope_floor, arena_scopes_live,
    arena_scope_release_address, arena_scope_stats, ArenaCacheCounts,
)
from core.member_abi import MemberCall, MemberMatrix, MEMBER_SCOPE_NONE, MEMBER_F32, MEMBER_I32
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST

#: The old block's floor (bindings/mojolearn/_arena_io.py RESIDENT_MIN_WORDS): a buffer below this many 4-byte words
#: is not kept resident (one synchronized put pays only on a big buffer).
comptime RESIDENT_MIN_WORDS = 1 << 16
#: The pin token a C caller's offered buffer carries (opaque to every cache: core/arena_state.mojo; the
#: search's own scope lends the same word, ensemble/ensemble_member.mojo `_SEARCH_LENT_PIN`).
comptime RESIDENT_LENT_PIN = 1
#: 4-byte words per stamp chunk: a FIXED split (the stamp of a buffer never depends on the host's core count).
comptime RESIDENT_STAMP_CHUNK = 1 << 18


@fieldwise_init
struct _ThreadScope(Copyable, Movable):
    """One thread's open scope: its `pthread_self` word, the scope's handle word, the nesting depth, and the stamp
    and length (4-byte words) last recorded for each host address offered in it."""
    var thread: Int
    var scope: Int
    var depth: Int
    var stamps: Dict[Int, UInt64]
    var lengths: Dict[Int, Int]


struct _ResidentThreads(Defaultable, Movable):
    """The open scopes of every thread (at most one row per thread) and the slot's lock word."""
    var lock: List[Int64]
    var rows: List[_ThreadScope]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.rows = List[_ThreadScope]()


comptime _RESIDENT_THREADS = SharedSlot[_ResidentThreads, "MojolearnResidentThreadsV1", 1]


def _thread_word() -> Int:
    return Int(external_call["pthread_self", UInt]())


def _lock_word(slot: UnsafePointer[_ResidentThreads, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())


def _row_of(slot: UnsafePointer[_ResidentThreads, MutUntrackedOrigin], thread: Int) -> Int:
    """The row of `thread`, or -1 (the lock held by the caller)."""
    for i in range(len(slot[].rows)):  # small-loop(the threads with an open scope: a handful)
        if slot[].rows[i].thread == thread:
            return i
    return -1


def resident_open(min_words: Int) raises -> Int:
    """Open a resident scope on the calling thread (or nest in its open one) and answer the scope's handle word.
    `min_words`: the floor in 4-byte words (RESIDENT_MIN_WORDS when the caller gives the default); a buffer below it
    is never kept. Once per block."""
    if min_words < 0:
        raise Error("ValueError: resident_open(): min_words is a count of 4-byte words, 0 or more, got "
            + String(min_words))
    var me = _thread_word()
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, me)
    if at >= 0:
        slot[].rows[at].depth += 1
        var nested = slot[].rows[at].scope
        shared_slot_unlock(word)
        return nested
    shared_slot_unlock(word)
    var scope = arena_scope_new(min_words)
    shared_slot_lock(word)
    slot[].rows.append(_ThreadScope(me, scope, 1, Dict[Int, UInt64](), Dict[Int, Int]()))
    shared_slot_unlock(word)
    return scope


def resident_close(scope: Int) raises:
    """End one level of the calling thread's scope `scope`; the outermost level frees every device copy the scope
    kept and the scope's state. Refused in words for a handle that is not this thread's open scope. Once per
    block."""
    var me = _thread_word()
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, me)
    if at < 0 or slot[].rows[at].scope != scope:
        shared_slot_unlock(word)
        raise Error("ValueError: resident_close(): " + String(scope) + " is not the resident scope this thread "
            + "opened (a scope is closed on the thread that opened it, once per resident_open)")
    if slot[].rows[at].depth > 1:
        slot[].rows[at].depth -= 1
        shared_slot_unlock(word)
        return
    _ = slot[].rows.pop(at)
    shared_slot_unlock(word)
    var failure = String("")
    try:
        var closed = arena_scope_close(scope)
        failure = closed.failure
    except error:
        failure = String(error)
    _ = arena_scope_finalize(scope)  # the state and the live count, then the pins (lent tokens: dropped)
    if failure.byte_length() > 0:
        raise Error("RuntimeError: resident_close(): " + failure)


def resident_active() -> Int:
    """The calling thread's open scope, MEMBER_SCOPE_NONE without one. Outside every scope of the process: one
    atomic load (`arena_scopes_live`). Never raises."""
    try:
        if not arena_scopes_live():
            return MEMBER_SCOPE_NONE
        var me = _thread_word()
        var slot = _RESIDENT_THREADS.get_or_create_ptr()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var at = _row_of(slot, me)
        var scope = slot[].rows[at].scope if at >= 0 else MEMBER_SCOPE_NONE
        shared_slot_unlock(word)
        return scope
    except:
        return MEMBER_SCOPE_NONE


@always_inline
def _mix(h: UInt64, w: UInt64) -> UInt64:
    # one bijective step in h for a fixed word: multiply by an odd constant, then rotate
    var v = (h ^ w) * UInt64(0x9E3779B97F4A7C15)
    return (v << UInt64(29)) | (v >> UInt64(35))


def resident_stamp(address: Int, words: Int) -> UInt64:
    """THE STAMP of `words` 4-byte host words at `address`: each fixed chunk mixed in order on its own task, the
    chunks' stamps mixed in chunk order. Equal words give an equal stamp on every host and core count."""
    var chunks = (words + RESIDENT_STAMP_CHUNK - 1) // RESIDENT_STAMP_CHUNK
    if chunks <= 0:
        return UInt64(0)
    var parts = List[UInt64](length=chunks, fill=UInt64(0))
    var pp = parts.unsafe_ptr()

    def one(c: Int) {imm address, imm words, imm pp}:
        var p = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)
        var lo = c * RESIDENT_STAMP_CHUNK
        var hi = min(lo + RESIDENT_STAMP_CHUNK, words)
        var h = UInt64(0x2545F4914F6CDD1D) ^ UInt64(c)
        for i in range(lo, hi):  # one chunk's words: this task's share of the stamp
            h = _mix(h, UInt64(p[i]))
        pp[c] = h

    host_parallelize(one, chunks, words)
    var stamp = UInt64(words)
    for c in range(chunks):  # small-loop(the chunks' stamps, in chunk order)
        stamp = _mix(stamp, parts[c])
    _ = len(parts)  # written by the tasks above, read here
    return stamp


def _settled(scope: Int, view: MemberMatrix, floor: Int) raises -> Bool:
    """Whether `view` (dense, 4-byte elements, on the host) may be offered in `scope`: at or above the floor, its
    stamp recorded, and every device copy of its address dropped first when the words there changed since the last
    offer (THE STAMP). Once per offered buffer per public call."""
    var words = view.rows * view.cols
    if words < max(floor, 1) or view.data == 0:
        return False
    var stamp = resident_stamp(view.data, words)
    var me = _thread_word()
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, me)
    if at < 0 or slot[].rows[at].scope != scope:
        shared_slot_unlock(word)
        return False
    var stale = False
    if view.data in slot[].rows[at].stamps:
        var known = slot[].rows[at].stamps.get(view.data, UInt64(0))
        var length = slot[].rows[at].lengths.get(view.data, -1)
        stale = known != stamp or length != words
    slot[].rows[at].stamps[view.data] = stamp
    slot[].rows[at].lengths[view.data] = words
    shared_slot_unlock(word)
    if stale:
        var dropped = arena_scope_release_address(scope, view.data)
        if dropped.failure.byte_length() > 0:
            raise Error("RuntimeError: mojolearn core: the resident scope could not drop the device copy of a buffer "
                + "whose words changed: " + dropped.failure)
    return True


def resident_withdraw(mut call: MemberCall):
    """The offer taken back after the member's call (`resident_offer` answered True): the call carries no scope or
    token any more, so a caller that reuses the call for other words offers them afresh (stamped again)."""
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    call.pin_kept = 0
    call.y_pin = 0
    call.y_pin_kept = 0
    call.weights_pin = 0
    call.weights_pin_kept = 0


def resident_offer(mut call: MemberCall, inputs_yw: Bool) raises -> Bool:
    """THE OFFER (module note): with an open scope on the calling thread, the call's X, y and weights that a member
    may keep resident get the scope and the lent token (y and weights only when `inputs_yw`: they are the caller's
    inputs, not a second output the member writes); True when something was offered (the caller then calls
    `resident_withdraw` after the member's call). A call that already carries a scope (a search's own, a META's
    unit) is left as it is. Outside every scope: one atomic load. The CPU column keeps nothing resident (its members
    read the host words in place, as the old block's host bindings did): compile-time nothing there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if call.scope != MEMBER_SCOPE_NONE:
        return False
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE:
        return False
    var floor = arena_scope_floor(scope)
    var offered = False
    if call.x.dense_host(MEMBER_F32) and _settled(scope, call.x, floor):
        call.pin = RESIDENT_LENT_PIN
        offered = True
    if inputs_yw and (call.y.dense_host(MEMBER_F32) or call.y.dense_host(MEMBER_I32)) and _settled(
            scope, call.y, floor):
        call.y_pin = RESIDENT_LENT_PIN
        offered = True
    if inputs_yw and call.weights.dense_host(MEMBER_F32) and _settled(scope, call.weights, floor):
        call.weights_pin = RESIDENT_LENT_PIN
        offered = True
    if offered:
        call.scope = scope
    return offered


def resident_scope_block(address: Int, words: Int, mut block: List[Int]) raises -> Int:
    """A function input's SCOPE BLOCK (core/scope_store_slot.mojo: scope, pin, kept) for the calling thread's open
    scope, written into `block` (three words) when the input may be kept resident (THE STAMP as for a member's
    input): its address, else 0 (no scope, below the floor). The caller keeps `block` alive through the operation
    that reads it. The CPU column: always 0 (compile time)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE or address == 0:
        return 0
    var view = MemberMatrix(address, words, 1, MEMBER_F32)
    if not _settled(scope, view, arena_scope_floor(scope)):
        return 0
    block = List[Int](length=3, fill=0)
    block[0] = scope
    block[1] = RESIDENT_LENT_PIN
    return Int(block.unsafe_ptr())


def resident_stats(scope_given: Int) raises -> List[ArenaCacheCounts]:
    """Each cache's (prefix, uploads, hits) of scope `scope_given` (-1: the calling thread's open scope); empty with
    no scope. The old block's `resident.stats()`."""
    var scope = resident_active() if scope_given < 0 else scope_given
    if scope == MEMBER_SCOPE_NONE:
        return List[ArenaCacheCounts]()
    return arena_scope_stats(scope)
