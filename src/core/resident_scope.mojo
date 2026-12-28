# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLER-HELD RESIDENT SCOPE OF THE C LIBRARY (lane doors-device, 2026-12-09; P1 of
~/mojolearn-evidence/briefs-20261209/deleted-doors-audit-RESULT.md; audited and reworked by doors-device-audit, same
day: the per-call cost, the thread key, the metric programs).

WHAT IT RESTORES. The old Python package's `with mojolearn._arena_io.resident():` (git show
e8b04101e1^:bindings/mojolearn/_arena_io.py) kept a GPU call's big inputs on the device ACROSS public calls: every
fit, predict, score, search, cross-validation, Stacking / CalibratedClassifierCV fold and metric in the block
uploaded each input buffer ONCE, keyed by the buffer's identity, and the block's end freed every device copy. It was
a measured speed path (AGENTS.md "A measured winner is never deleted on reasoning"), and the core still carries every
member's resident route (core/arena_cache_run.mojo `arena_scope_store_put` and its callers: the META kinds, the search
RUN, KMeans, the neighbors, forests, density, manifold, mixture, spectral and hierarchy members). The C library opened
no scope, so `MemberCall.scope` was always MEMBER_SCOPE_NONE through C and those routes were unreachable.

THE SCOPE, PER CALLING THREAD. `resident_open(min_words)` makes a scope state (core/arena_cache_run.mojo
`arena_scope_new`) the CALLING THREAD's active scope and answers its handle word; a second open on the same thread
nests (the same handle; the outermost's copies are shared, as the old block nested). `resident_close(handle)` on the
same thread ends one level; the outermost close frees every device copy (`arena_scope_close`) and the state. The
thread's scope is a pthread key's value (the handle plus one; created once per process, the pattern of
core/device_work_lock.mojo `_guest_key`), so a thread reads its own scope with no lock, and a NEW thread never sees
another thread's scope even when the system reuses a finished thread's id. THREADS (capi/mojolearn_core.h): two
threads never share a scope or its device copies; a scope is closed on the thread that opened it (another thread's
close is refused in words). A caller whose language moves its tasks between OS threads between two C calls (Go) pins
the task to its thread for the block (runtime.LockOSThread; the Go package's `WithResident` does it). A thread that
ends with its scope open leaves that scope's device copies until the process ends: the caller closes what it opens,
as every handle (the adapters' block forms close on every path).

THE OFFER (`resident_offer`, once per public member call, right before the member's own FIT or call, after the
core's casts: core/member_host_door.mojo `_fit_steps` and `_apply`). With an active scope on the calling thread, the
call's X (dense row-major float32 on the host), y and sample weights (dense float32, or int32 class codes for y) at
or above the scope's floor are offered to the member: `call.scope` the handle and `call.pin` / `call.y_pin` /
`call.weights_pin` the lent token RESIDENT_LENT_PIN (THE PIN RULE of core/member_abi.mojo: an opaque nonzero word;
the close's returned pins are dropped). A member with MEMBER_CAN_SCOPE then finds the buffer in the scope's cache (no
upload) or puts it once. A call with no scope, a member that reads no scope, a view below the floor, a device-home or
strided view: nothing changes.

THE IDENTITY RULE (the old block's contract, restated for memory a caller lends per call). The old cache held a
reference to the caller's array, so its address could not be reused while the entry lived, and "inside `resident()`
the caller promises not to write into a buffer it has already handed to a binding". A C caller lends memory for one
call, so the scope keys each offered buffer by its address and length, and the caller declares, by opening the
scope, that a buffer it hands inside the scope keeps its words, and stays allocated, until the close (the Python
package keeps a reference to every array argument of the block, as the old block did:
python_capi/mojolearn_capi/_runtime.py `resident`). A CONSTANT-TIME GUARD backs that promise: each buffer the caller
lent is stamped from a fixed sample of its words (`resident_sample_stamp`: its first and last RESIDENT_EDGE words and
RESIDENT_SAMPLES words at fixed scattered positions, about 80 reads, independent of the buffer's length), and a
buffer whose length or sample changed since the scope last saw its address has every device copy put from that
address dropped first (`arena_scope_release_address`), so the member uploads the new words. A change that the sample
does not see is the caller's breach of the promise, as before. A buffer the CORE made for this call (a cast, an
as-given copy, the label codes, a densified sparse X: the door names them, `held`) lives only for the call, and its
address is reused by the next call's copy, so no caller promise covers it: it is stamped WHOLE (`resident_stamp`, one
parallel read, bounded by the cast that just wrote it). So are a function's and a metric program's inputs
(`resident_scope_block`, `resident_metric_slots`), which may be the entry's own converted copies or temporaries: their
operation reads every word anyway. Same words: the device copy holds exactly those words, so the answer is the same
bits with and without the scope (verify lanes identity.resident-scope.*, `same_as` their scope-less twins).

THE KEPT CONVERSIONS (2026-12-17, `resident_conversion`). A function's admission converts a caller's array the entry
does not take as given (float64 to float32, an integer to float, a column-major matrix to row order) into a copy of its
own per call, whose address the next call's copy does not keep: a function input or metric input kept by its address
was found again only by allocator chance. Inside a scope the copy is the scope's, kept under the caller's buffer
(address, length, the conversion, the whole stamp of the caller's words) until the close: the next call on the same
words finds the same copy, converts nothing, and every device copy kept by its address is found again by rule; a
metric program puts such a copy on first sight (`resident_metric_slots`). The metric function entries' derived inputs
(a label vector's codes over its own classes, int64 labels narrowed to int32, signed codes) are kept under the
caller's buffer too (`resident_kept_slot`; metrics/metrics_fn_kept.mojo).

COST. Outside every caller-held scope of the process: one named-slot probe (lock-free) and one atomic load per public
call (`resident_active`), per converted array, and per metric function call (metrics/metrics_fn_kept.mojo
`fn_kept_open`); no allocation, no lock. Inside a scope: one pthread_getspecific, one short lock to read the floor,
and per offered buffer the sample stamp (constant) or the whole stamp (a core copy, a function's or a metric's input,
a converted array's caller words) and one short lock for its dictionary row. Nothing is added inside a member's loop.

Serial by nature: the table is a handful of scopes' rows behind one lock word; the whole stamp splits across the cores.
"""
from std.atomic import Atomic, Ordering
from std.collections import Dict
from std.ffi import c_int, external_call
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.arena_cache_run import (
    arena_scope_new, arena_scope_close, arena_scope_finalize, arena_scope_release_address, arena_scope_stats,
    arena_scope_store_put, ArenaCacheCounts, ARENA_PREFIX_X_PREP, ArenaCachePut, ArenaStoreOps,
    arena_store_ops_transport, arena_scope_cache, arena_cache_put, arena_cache_free,
)
from core.arena_state import ARENA_CACHES, arena_handle
from core.entry_table import EntryRef
from core.member_abi import MemberCall, MemberMatrix, MEMBER_SCOPE_NONE, MEMBER_F32, MEMBER_I32
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.store_entry_table import xp_store_ref
from core.xmetrics_descriptor_schema import MP_MODE, MP_VENDOR

#: The old block's floor (bindings/mojolearn/_arena_io.py RESIDENT_MIN_WORDS): a buffer below this many 4-byte words
#: is not kept resident (one synchronized put pays only on a big buffer).
comptime RESIDENT_MIN_WORDS = 1 << 16
#: The pin token a C caller's offered buffer carries (opaque to every cache: core/arena_state.mojo; the
#: search's own scope lends the same word, ensemble/ensemble_member.mojo `_SEARCH_LENT_PIN`).
comptime RESIDENT_LENT_PIN = 1
#: 4-byte words per whole-stamp chunk: a FIXED split (the stamp of a buffer never depends on the host's core count).
comptime RESIDENT_STAMP_CHUNK = 1 << 18
#: THE SAMPLE STAMP: the words read at each end of a buffer, and the scattered words read between them
comptime RESIDENT_EDGE = 8
comptime RESIDENT_SAMPLES = 64
#: the table's words: the count of open caller-held scopes in the process, then the threads' pthread key plus one
comptime _LIVE_AT = 0
comptime _KEY_AT = 1


@fieldwise_init
struct _Converted(Copyable, Movable):
    """THE KEPT CONVERSION of one caller buffer (`resident_conversion`): the caller's buffer (`source`, `bytes`), the
    conversion (`kind`: the admission's source dtype, target dtype and layout words; `rows` x `cols`), the WHOLE stamp
    of the caller's words the copy was made from, the copy's finiteness verdict, whether the copy is complete
    (`ready`: a conversion refused part way leaves it not ready), and the copy itself (owned by the scope: its address
    never moves until the close)."""
    var source: Int
    var bytes: Int
    var kind: Int
    var rows: Int
    var cols: Int
    var stamp: UInt64
    var finite: Bool
    var ready: Bool
    var words: List[UInt8]


@fieldwise_init
struct _ScopeRow(Copyable, Movable):
    """One open caller-held scope: its handle word, the nesting depth, its floor (4-byte words), the stamp last
    recorded for each host address offered in it, and its kept conversions (`converted`, found by `by_key`: the
    conversion's key word; `copies`: each kept copy's address, so a metric program puts it on first sight)."""
    var scope: Int
    var depth: Int
    var floor: Int
    var seen: Dict[Int, UInt64]
    var converted: List[_Converted]
    var by_key: Dict[Int, Int]
    var copies: Dict[Int, Int]


struct _ResidentThreads(Defaultable, Movable):
    """The open caller-held scopes of the process (one row per scope, at most one scope per thread), the slot's lock
    word, and the live count and pthread key words (atomic)."""
    var lock: List[Int64]
    var words: List[Int64]
    var rows: List[_ScopeRow]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.words = List[Int64](length=2, fill=Int64(0))
        self.rows = List[_ScopeRow]()


# V2 (doors-device-audit): the thread rows became scope rows and the key / live words were added; V3 (2026-12-17): the
# rows hold the scope's kept conversions
comptime _RESIDENT_THREADS = SharedSlot[_ResidentThreads, "MojolearnResidentThreadsV3", 3]
comptime _Words = MutPointer[Int64, MutUntrackedOrigin]


def _lock_word(slot: Pointer[_ResidentThreads, MutUntrackedOrigin]) -> _Words:
    return _Words(unsafe_from_address=Int(slot[].lock.unsafe_ptr()))


def _table_words(slot: Pointer[_ResidentThreads, MutUntrackedOrigin]) -> _Words:
    return _Words(unsafe_from_address=Int(slot[].words.unsafe_ptr()))


def _row_of(slot: Pointer[_ResidentThreads, MutUntrackedOrigin], scope: Int) -> Int:
    """The row of `scope`, or -1 (the lock held by the caller)."""
    for i in range(len(slot[].rows)):  # small-loop(the open caller-held scopes: one per thread that opened one)
        if slot[].rows[i].scope == scope:
            return i
    return -1


def _thread_key(slot: Pointer[_ResidentThreads, MutUntrackedOrigin]) -> Int:
    """The threads' pthread key, created at the first open of the process (a racing creator that loses deletes its
    own key; core/device_work_lock.mojo `_guest_key`); -1 when none could be made."""
    var words = _table_words(slot)
    var key = Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_KEY_AT))
    if key != 0:
        return Int(key - 1)
    var made = List[Int64](length=1, fill=Int64(0))
    if external_call["pthread_key_create", c_int](Int(made.unsafe_ptr()), 0) != 0:
        return -1
    var mine = Int64(made[0]) + 1
    var expected = Int64(0)
    if Atomic.compare_exchange[
        success_ordering=Ordering.SEQUENTIAL,
        failure_ordering=Ordering.ACQUIRE,
    ](words.unsafe_offset(_KEY_AT), expected, mine):
        return Int(mine - 1)
    _ = external_call["pthread_key_delete", c_int](Int(mine - 1))
    return Int(expected - 1)


def _thread_scope(slot: Pointer[_ResidentThreads, MutUntrackedOrigin]) -> Int:
    """The calling thread's open scope (its key's value minus one), MEMBER_SCOPE_NONE without one."""
    var key = Atomic.load[ordering=Ordering.ACQUIRE](_table_words(slot).unsafe_offset(_KEY_AT))
    if key == 0:
        return MEMBER_SCOPE_NONE
    var mark = external_call["pthread_getspecific", Int](Int(key - 1))
    if mark == 0:
        return MEMBER_SCOPE_NONE
    return mark - 1


def resident_open(min_words: Int) raises -> Int:
    """Open a resident scope on the calling thread (or nest in its open one) and answer the scope's handle word.
    `min_words`: the floor in 4-byte words (RESIDENT_MIN_WORDS when the caller gives the default); a buffer below it
    is never kept. By opening it the caller declares that every buffer it hands a call inside the scope keeps its
    words and stays allocated until the close (module note, THE IDENTITY RULE). Once per block."""
    if min_words < 0:
        raise Error("ValueError: resident_open(): min_words is a count of 4-byte words, 0 or more, got "
            + String(min_words))
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var key = _thread_key(slot)
    if key < 0:
        raise Error("RuntimeError: resident_open(): the system gave no thread key for the scope")
    var word = _lock_word(slot)
    var open = _thread_scope(slot)
    if open != MEMBER_SCOPE_NONE:
        shared_slot_lock(word)
        var at = _row_of(slot, open)
        if at >= 0:
            slot[].rows[at].depth += 1
        shared_slot_unlock(word)
        if at >= 0:
            return open
    var scope = arena_scope_new(min_words)
    shared_slot_lock(word)
    slot[].rows.append(_ScopeRow(scope, 1, min_words, Dict[Int, UInt64](), List[_Converted](), Dict[Int, Int](),
                                 Dict[Int, Int]()))
    shared_slot_unlock(word)
    _ = Atomic[Int64].fetch_add(_table_words(slot).unsafe_offset(_LIVE_AT), Int64(1))  # before the thread's mark is visible
    _ = external_call["pthread_setspecific", c_int](key, scope + 1)
    return scope


def resident_close(scope: Int) raises:
    """End one level of the calling thread's scope `scope`; the outermost level frees every device copy the scope
    kept and the scope's state. Refused in words for a handle that is not this thread's open scope. Once per
    block."""
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    var at = -1
    shared_slot_lock(word)
    if _thread_scope(slot) == scope and scope != MEMBER_SCOPE_NONE:
        at = _row_of(slot, scope)
    if at < 0:
        shared_slot_unlock(word)
        raise Error("ValueError: resident_close(): " + String(scope) + " is not the resident scope this thread "
            + "opened (a scope is closed on the thread that opened it, once per resident_open)")
    if slot[].rows[at].depth > 1:
        slot[].rows[at].depth -= 1
        shared_slot_unlock(word)
        return
    _ = slot[].rows.pop(at)
    shared_slot_unlock(word)
    _ = external_call["pthread_setspecific", c_int](_thread_key(slot), 0)
    _ = Atomic[Int64].fetch_add(_table_words(slot).unsafe_offset(_LIVE_AT), Int64(-1))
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
    """The calling thread's open scope, MEMBER_SCOPE_NONE without one. Outside every caller-held scope of the
    process: one named-slot probe and one atomic load; inside one, one pthread_getspecific more. No lock. Never
    raises."""
    try:
        var slot = _RESIDENT_THREADS.get_or_create_ptr()
        if Atomic.load[ordering=Ordering.ACQUIRE](_table_words(slot).unsafe_offset(_LIVE_AT)) == 0:
            return MEMBER_SCOPE_NONE
        return _thread_scope(slot)
    except:
        return MEMBER_SCOPE_NONE


def _floor_of(scope: Int) raises -> Int:
    """The floor of open scope `scope` (one short lock); -1 when it is not open."""
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, scope)
    var floor = slot[].rows[at].floor if at >= 0 else -1
    shared_slot_unlock(word)
    return floor


@always_inline
def _mix(h: UInt64, w: UInt64) -> UInt64:
    # one bijective step in h for a fixed word: multiply by an odd constant, then rotate
    var v = (h ^ w) * UInt64(0x9E3779B97F4A7C15)
    return (v << UInt64(29)) | (v >> UInt64(35))


def resident_stamp(address: Int, words: Int) -> UInt64:
    """THE WHOLE STAMP of `words` 4-byte host words at `address`: each fixed chunk mixed in order on its own task,
    the chunks' stamps mixed in chunk order. Equal words give an equal stamp on every host and core count."""
    var chunks = (words + RESIDENT_STAMP_CHUNK - 1) // RESIDENT_STAMP_CHUNK
    if chunks <= 0:
        return UInt64(0)
    var parts = List[UInt64](length=chunks, fill=UInt64(0))
    var pp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(parts.unsafe_ptr()))
    var src = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)

    def one(c: Int) {imm src, imm words, imm pp}:
        var lo = c * RESIDENT_STAMP_CHUNK
        var hi = min(lo + RESIDENT_STAMP_CHUNK, words)
        var h = UInt64(0x2545F4914F6CDD1D) ^ UInt64(c)
        for i in range(lo, hi):  # one chunk's words: this task's share of the stamp
            h = _mix(h, UInt64(src[unsafe_offset=i]))
        pp[unsafe_offset=c] = h

    host_parallelize(one, chunks, words)
    var stamp = UInt64(words)
    for c in range(chunks):  # small-loop(the chunks' stamps, in chunk order)
        stamp = _mix(stamp, parts[c])
    _ = len(parts)  # written by the tasks above, read here
    return stamp


def resident_sample_stamp(address: Int, words: Int) -> UInt64:
    """THE SAMPLE STAMP of `words` >= 1 4-byte host words at `address` (module note, THE IDENTITY RULE): the first and
    last RESIDENT_EDGE words and RESIDENT_SAMPLES words at fixed scattered positions (a multiplicative walk, so a
    row-major buffer's samples fall on many columns), each mixed with its position, and the length. About 80 reads
    whatever the length: the guard behind the caller's promise, not a proof of equal words."""
    var src = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)
    var h = _mix(UInt64(0x9E6C63D0676A9A99), UInt64(words))
    var edge = min(RESIDENT_EDGE, words)
    for i in range(edge):  # small-loop(the first RESIDENT_EDGE words)
        h = _mix(h, UInt64(src[unsafe_offset=i]))
    for i in range(words - edge, words):  # small-loop(the last RESIDENT_EDGE words)
        h = _mix(h, UInt64(src[unsafe_offset=i]))
    for k in range(RESIDENT_SAMPLES):  # small-loop(the fixed scattered samples)
        var at = Int((UInt64(k + 1) * UInt64(0x9E3779B97F4A7C15)) % UInt64(words))
        h = _mix(h, UInt64(src[unsafe_offset=at]) ^ (UInt64(at) << UInt64(32)))
    return h


comptime _SETTLE_NO = -1  # below the floor, no address, or the scope is not open
comptime _SETTLE_FIRST = 0  # the address not seen in the scope before (its stamp recorded now)
comptime _SETTLE_SAME = 1  # seen before with the same stamp
comptime _SETTLE_CHANGED = 2  # seen before with another stamp (its device copies dropped)


def _settled(scope: Int, address: Int, words: Int, whole: Bool, floor: Int) raises -> Bool:
    """Whether the `words` 4-byte host words at `address` may be kept in `scope` (`_settle`)."""
    var owned = False
    return _settle(scope, address, words, whole, floor, owned) != _SETTLE_NO


def _settle(scope: Int, address: Int, words: Int, whole: Bool, floor: Int, mut owned: Bool) raises -> Int:
    """The `words` 4-byte host words at `address` in `scope` (a _SETTLE_* answer): at or above the floor, its stamp
    recorded (whole: `resident_stamp`; else the constant-time `resident_sample_stamp`), and every device copy of its
    address dropped first when the stamp (it folds in the length) changed since the last offer (module note).
    `owned`: the address is one of the scope's kept conversions (`resident_conversion`), whose address lives until
    the close. Once per offered buffer per public call."""
    owned = False
    if words < max(floor, 1) or address == 0:
        return _SETTLE_NO
    var stamp = resident_stamp(address, words) if whole else resident_sample_stamp(address, words)
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, scope)
    if at < 0:
        shared_slot_unlock(word)
        return _SETTLE_NO
    var state = _SETTLE_FIRST
    if address in slot[].rows[at].seen:
        state = _SETTLE_SAME if slot[].rows[at].seen[address] == stamp else _SETTLE_CHANGED
    slot[].rows[at].seen[address] = stamp
    owned = address in slot[].rows[at].copies
    shared_slot_unlock(word)
    if state == _SETTLE_CHANGED:
        var dropped = arena_scope_release_address(scope, address)
        if dropped.failure.byte_length() > 0:
            raise Error("RuntimeError: mojolearn core: the resident scope could not drop the device copy of a buffer "
                + "whose words changed: " + dropped.failure)
    return state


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


def resident_offer_scope(call: MemberCall) -> Int:
    """The scope a public member call may be offered to (THE OFFER), MEMBER_SCOPE_NONE when nothing is offered: the
    CPU column (compile time), a call that already carries a scope (a search's own, a META's unit), or a thread with
    no caller-held scope (one named-slot probe and one atomic load outside every such scope). The door builds its
    `held` list only when this answers a scope."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return MEMBER_SCOPE_NONE
    if call.scope != MEMBER_SCOPE_NONE:
        return MEMBER_SCOPE_NONE
    return resident_active()


def _held_here(address: Int, held: List[Int]) -> Bool:
    for i in range(len(held)):  # small-loop(the door's own buffers of this call: a handful)
        if held[i] != 0 and held[i] == address:
            return True
    return False


def resident_offer(mut call: MemberCall, scope: Int, inputs_yw: Bool, held: List[Int]) raises -> Bool:
    """THE OFFER (module note) in `scope` (`resident_offer_scope`'s answer): the call's X, y and weights that a member
    may keep resident get the scope and the lent token (y and weights only when `inputs_yw`: they are the caller's
    inputs, not a second output the member writes); True when something was offered (the caller then calls
    `resident_withdraw` after the member's call). `held`: the addresses of the buffers the door made for this call (a
    view at one of them is stamped whole; any other is the caller's and gets the constant-time sample)."""
    if scope == MEMBER_SCOPE_NONE:
        return False
    var floor = _floor_of(scope)
    if floor < 0:
        return False
    var offered = False
    if call.x.dense_host(MEMBER_F32) and _settled(scope, call.x.data, call.x.rows * call.x.cols,
                                                    _held_here(call.x.data, held), floor):
        call.pin = RESIDENT_LENT_PIN
        offered = True
    if inputs_yw and (call.y.dense_host(MEMBER_F32) or call.y.dense_host(MEMBER_I32)) and _settled(
            scope, call.y.data, call.y.rows * call.y.cols, _held_here(call.y.data, held), floor):
        call.y_pin = RESIDENT_LENT_PIN
        offered = True
    if inputs_yw and call.weights.dense_host(MEMBER_F32) and _settled(
            scope, call.weights.data, call.weights.rows * call.weights.cols, _held_here(call.weights.data, held),
            floor):
        call.weights_pin = RESIDENT_LENT_PIN
        offered = True
    if offered:
        call.scope = scope
    return offered


def resident_scope_block(address: Int, words: Int, mut block: List[Int]) raises -> Int:
    """A function input's SCOPE BLOCK (core/scope_store_slot.mojo: scope, pin, kept) for the calling thread's open
    scope, written into `block` (three words) when the input may be kept resident (stamped WHOLE: a function's input
    may be its entry's converted copy; module note): its address, else 0 (no scope, below the floor). The caller
    keeps `block` alive through the operation that reads it. The CPU column: always 0 (compile time)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE or address == 0:
        return 0
    if not _settled(scope, address, words, True, _floor_of(scope)):
        return 0
    block = List[Int](length=3, fill=0)
    block[0] = scope
    block[1] = RESIDENT_LENT_PIN
    return Int(block.unsafe_ptr())


@fieldwise_init
struct ResidentConversion(Copyable, Movable):
    """`resident_conversion`'s answer: the scope's copy (`address`, 0: none, the caller converts into its own buffer
    as outside a scope), whether it already holds the conversion of the caller's present words (`found`, with its
    finiteness verdict `finite`), and what `resident_conversion_made` records once the caller has written it."""
    var index: Int
    var address: Int
    var found: Bool
    var finite: Bool
    var stamp: UInt64


def resident_conversion_none() -> ResidentConversion:
    """No kept conversion: the caller converts into its own buffer."""
    return ResidentConversion(-1, 0, False, False, UInt64(0))


def resident_conversion(source: Int, source_bytes: Int, kind: Int, rows: Int, cols: Int,
                        copy_bytes: Int) raises -> ResidentConversion:
    """THE KEPT CONVERSION (2026-12-17). The admission converts a caller's array that the entry does not take as
    given (float64 to float32, an integer to float, a column-major matrix to row order: core/function_call.mojo
    `_admit_view`) into a copy of its own, ONCE PER CALL, so outside a scope every call's copy is a new buffer, and
    inside one a metric program or a function input kept by its address was found again only when the allocator
    happened to hand the next call's copy the same address (verify's identity.resident-scope.metric-regression passed
    by that luck). Inside the calling thread's caller-held scope the copy is the SCOPE's, kept under the CALLER's
    buffer (`source`, `source_bytes`), the conversion (`kind`: the source dtype, the target dtype and the layout
    words; `rows` x `cols`) and the WHOLE stamp of the caller's words (`resident_stamp`, the content rule every
    function input of the scope follows): the next call on the same buffer with the same words finds it (`found`:
    no conversion, the same address), so every device copy kept by that address is found again by rule. Changed words
    (or a conversion refused part way) are converted again into the same copy, and the copy's own stamp then drops
    its device copies (`_settle`). The copy lives until the close; the caller's buffer is the scope's promise (THE
    IDENTITY RULE), and an entry reads its admitted arrays and never writes them (a borrowed array is the caller's
    own). No kept conversion (address 0): no scope, the CPU column (compile time), a copy below the floor, a source
    that is not whole 4-byte words, another conversion under the same key word. Inside a scope: one whole stamp of
    the caller's words and two short locks per converted array per call; outside every scope one named-slot probe
    and one atomic load, no allocation, no lock."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return resident_conversion_none()
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE or source == 0 or source_bytes <= 0 or (source_bytes & 3) != 0 or copy_bytes <= 0:
        return resident_conversion_none()
    var floor = _floor_of(scope)
    if floor < 0 or copy_bytes // 4 < max(floor, 1):
        return resident_conversion_none()
    var stamp = resident_stamp(source, source_bytes // 4)
    var mixed = _mix(_mix(_mix(_mix(_mix(UInt64(0x51ED270B6A3C9E2F), UInt64(source)), UInt64(source_bytes)),
                                UInt64(kind)), UInt64(rows)), UInt64(cols))
    var key = Int(mixed >> UInt64(1))
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, scope)
    if at < 0:
        shared_slot_unlock(word)
        return resident_conversion_none()
    if key in slot[].rows[at].by_key:
        var i = slot[].rows[at].by_key[key]
        var same = (slot[].rows[at].converted[i].source == source and slot[].rows[at].converted[i].bytes == source_bytes
                    and slot[].rows[at].converted[i].kind == kind and slot[].rows[at].converted[i].rows == rows
                    and slot[].rows[at].converted[i].cols == cols
                    and len(slot[].rows[at].converted[i].words) >= copy_bytes)
        if not same:
            shared_slot_unlock(word)
            return resident_conversion_none()  # another conversion under the same key word: this call's own copy
        var address = Int(slot[].rows[at].converted[i].words.unsafe_ptr())
        var found = slot[].rows[at].converted[i].ready and slot[].rows[at].converted[i].stamp == stamp
        var finite = slot[].rows[at].converted[i].finite
        if not found:
            slot[].rows[at].converted[i].ready = False  # written again by this call (`resident_conversion_made`)
        shared_slot_unlock(word)
        return ResidentConversion(i, address, found, finite, stamp)
    shared_slot_unlock(word)
    var words = List[UInt8](unsafe_uninit_length=copy_bytes)  # every byte is written by the caller's conversion
    var address = Int(words.unsafe_ptr())
    shared_slot_lock(word)
    at = _row_of(slot, scope)  # (only this thread closes its scope: still open)
    if at < 0:
        shared_slot_unlock(word)
        return resident_conversion_none()
    var i = len(slot[].rows[at].converted)
    # the copy moves into the row; its bytes stay where they are until the close
    slot[].rows[at].converted.append(_Converted(source, source_bytes, kind, rows, cols, stamp, False, False, words^))
    slot[].rows[at].by_key[key] = i
    slot[].rows[at].copies[address] = i
    shared_slot_unlock(word)
    return ResidentConversion(i, address, False, False, stamp)


def resident_conversion_made(conversion: ResidentConversion, finite: Bool) raises:
    """The caller wrote `conversion`'s copy whole from the caller's words it was stamped from: recorded complete, with
    its finiteness verdict (a conversion refused part way never reaches here and stays not ready). Once per converted
    array per call inside a scope; nothing without a kept conversion."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return
    if conversion.address == 0 or conversion.found:
        return
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE:
        return
    var slot = _RESIDENT_THREADS.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var at = _row_of(slot, scope)
    if (at >= 0 and conversion.index >= 0 and conversion.index < len(slot[].rows[at].converted)
            and Int(slot[].rows[at].converted[conversion.index].words.unsafe_ptr()) == conversion.address):
        slot[].rows[at].converted[conversion.index].stamp = conversion.stamp
        slot[].rows[at].converted[conversion.index].finite = finite
        slot[].rows[at].converted[conversion.index].ready = True
    shared_slot_unlock(word)


def _metric_store_refusal(mode: Int, vendor: Int, cause: String) -> String:
    # the words of metrics/metric_store_refusal.mojo `metric_store_refusal("x_metrics", ...)` (the old door's
    # bindings/x_metrics_resident_door.mojo `metric_store_ref`), written here so the core imports no family unit
    return ("RuntimeError: x_metrics: the " + ("identical" if mode == 1 else "fast") + " GPU image (vendor "
            + String(vendor) + ") keeps device-resident inputs in the x_prep store, but the base binding of the "
            + "same tier and vendor is not connected or does not match (" + cause + "); install mojolearn "
            + "binaries of one build")


def _metric_store(program: NativeDescriptorCall) raises -> EntryRef:
    """The x_prep store of the metric program image's tier and vendor (two entry calls and the table read), refused in
    the old words (`_metric_store_refusal`) when the image cannot reach it, never sent to the host route."""
    var mode = native_descriptor_call(program, MP_MODE, [], [], [])
    var vendor = native_descriptor_call(program, MP_VENDOR, [], [], [])
    try:
        return xp_store_ref(mode, vendor)
    except error:
        raise Error(_metric_store_refusal(mode, vendor, String(error)))


#: The scope caches of a label vector's codes kept under THE CALLER'S LABEL BUFFER (`resident_codes_slot`), one per
#: label width: within one cache a key's word count fixes the row count, so a buffer read as int32 and as int64 labels
#: never meets the other's codes.
comptime RESIDENT_CODES_I32_PREFIX = "metric_codes_i32"
comptime RESIDENT_CODES_I64_PREFIX = "metric_codes_i64"


def resident_keyed_put(scope: Int, store: EntryRef, ops: ArenaStoreOps, prefix: String, key_address: Int,
                       key_words: Int, codes_address: Int, n: Int, pin: Int) raises -> ArenaCachePut:
    """THE KEYED PUT: the slot of the `n` int32 words at `codes_address` kept under the key (`key_address`,
    `key_words`) of the caller's buffer they are a fixed function of, in `scope`'s `prefix` cache on the family store
    `store` (operation numbers `ops`; never the "x_prep" cache, whose entries hold the words found at their key):
    found (a hit; nothing goes up), or put once and published with `pin` (`.pinned`: the cache kept the pin; else the
    caller drops it). A lost publication race frees this call's own slot. One body for model selection's split codes
    (model_selection/msel_scope_codes.mojo) and the label metrics' codes (`resident_codes_slot`). Once per kept vector
    per call."""
    var word = arena_scope_cache(scope, store, ops, prefix)
    var lookup = ARENA_CACHES.acquire(arena_handle(word))
    var found = lookup[].find(key_address, key_words, True)
    if found >= 0:
        return ArenaCachePut(found, False)
    var store_id = arena_cache_put(store, ops, codes_address, n)
    var kept = store_id
    try:
        # Acquire after the put: a cache released meanwhile refuses here.
        var lease = ARENA_CACHES.acquire(arena_handle(word))
        kept = lease[].publish(key_address, key_words, store_id, pin)
    except error:
        try:
            arena_cache_free(store, ops, store_id)
        except cleanup_error:
            raise Error("RuntimeError: label codes publication failed: " + String(error)
                        + "; cleanup of the unpublished slot " + String(store_id) + " also failed: "
                        + String(cleanup_error))
        raise error^
    if kept != store_id:
        arena_cache_free(store, ops, store_id)
        return ArenaCachePut(kept, False)
    return ArenaCachePut(store_id, True)


#: int64 labels narrowed to int32 (metrics/metrics_fn_labels.mojo `fn_i32_labels`): the table metrics' raw labels
comptime RESIDENT_NARROW_I32_PREFIX = "metric_narrow_i32"
#: int32 labels' signed codes (core/labels_score_encode.mojo `score_encode_signed`: silhouette's), one cache per width
#: of the caller's labels
comptime RESIDENT_SIGNED_I32_PREFIX = "metric_signed_i32"
comptime RESIDENT_SIGNED_I64_PREFIX = "metric_signed_i64"


def resident_kept_slot(program: NativeDescriptorCall, prefix: String, key_address: Int, key_words: Int,
                       words_address: Int, n: Int) raises -> Int:
    """THE KEPT DERIVED INPUT: inside the calling thread's open scope, the slot of the x_prep store of the metric
    program image's tier and vendor holding the `n` 4-byte words at `words_address`, a FIXED FUNCTION (named by
    `prefix`: one cache per function, never "x_prep") of the caller's buffer (`key_address`, `key_words` 4-byte
    words), kept under that buffer's key (`resident_keyed_put`). The buffer is stamped WHOLE (it may be the entry's
    own copy; a changed stamp drops every device copy of its address first, THE IDENTITY RULE), so a found slot holds
    what the put would upload: the same words, the same bits. -1: no scope, the CPU column (compile time), below the
    floor. Once per kept vector per call; outside every scope one named-slot probe and one atomic load."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return -1
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE or key_address == 0 or words_address == 0 or n <= 0:
        return -1
    if not _settled(scope, key_address, key_words, True, _floor_of(scope)):
        return -1
    var put = resident_keyed_put(scope, _metric_store(program), arena_store_ops_transport(), prefix, key_address,
                                 key_words, words_address, n, RESIDENT_LENT_PIN)
    return put.store_id


def resident_codes_slot(program: NativeDescriptorCall, key_address: Int, key_words: Int, wide: Bool,
                        codes_address: Int, n: Int) raises -> Int:
    """THE KEPT LABEL CODES (2026-12-17; the old door's resident label pair, e8b04101e1^
    bindings/metrics_slot_door.mojo `mc_resident_pair`, kept the caller's label vectors on the device inside
    `resident()`; the C path uploaded the host codes on every call, so a label metric inside the caller-held scope
    kept nothing): inside the calling thread's open scope, the slot of the x_prep store of the metric program image's
    tier and vendor holding the `n` int32 codes at `codes_address` of the caller's label buffer (`key_address`,
    `key_words` 4-byte words; `wide`: int64 labels), kept under that buffer's key (`resident_keyed_put`, prefix
    RESIDENT_CODES_I64_PREFIX / RESIDENT_CODES_I32_PREFIX). The codes are a fixed function of the label words (each
    side's codes over its own sorted classes), and the buffer is stamped WHOLE (it may be the entry's own copy; a
    changed stamp drops every device copy of its address first, THE IDENTITY RULE), so a found slot holds what the
    put would upload: the same words, the same bits. -1: no scope, the CPU column (compile time), below the floor.
    Once per label vector per call; outside every scope one named-slot probe and one atomic load. (The one body is
    `resident_kept_slot`.)"""
    return resident_kept_slot(program, String(RESIDENT_CODES_I64_PREFIX) if wide else String(RESIDENT_CODES_I32_PREFIX),
                              key_address, key_words, codes_address, n)


def resident_input_slot(program: NativeDescriptorCall, address: Int, words: Int) raises -> Int:
    """A metric program's input that a function entry hands as given (a label metric's sample weights), kept in the
    calling thread's open scope's "x_prep" cache of the program image's store: found, or put once (stamped WHOLE, as
    every function input: `resident_scope_block`). -1: no scope, the CPU column (compile time), below the floor. Once
    per input per call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return -1
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE or address == 0:
        return -1
    if not _settled(scope, address, words, True, _floor_of(scope)):
        return -1
    var put = arena_scope_store_put(scope, _metric_store(program), ARENA_PREFIX_X_PREP, address, words,
                                    RESIDENT_LENT_PIN)
    return put.store_id


def resident_metric_slots(program: NativeDescriptorCall, addresses_at: Int, sizes_at: Int,
                          count: Int) raises -> List[Int]:
    """THE METRIC PROGRAMS' RESIDENT INPUTS (doors-device-audit, part B: the old door's metric slot rule,
    bindings/arena_prog_native_door.mojo `metric_inputs_unpack` and bindings/metrics_slot_door.mojo at e8b04101e1^):
    inside the calling thread's caller-held scope, each of the program's `count` buffer inputs (`addresses_at` /
    `sizes_at`: 4-byte words) at or above the floor is the slot of the x_prep store of the program image's tier and
    vendor that holds its words (found in the scope's "x_prep" cache, or put once), stamped WHOLE (an entry's input may
    be its own converted copy or temporary); -1 for an input kept on the host. Empty (no allocation) outside a scope,
    on the CPU column (compile time) and when no input was kept: the run then reads every input from the host as
    before. A GPU image whose store cannot be reached is refused in the old words (`metric_store_refusal`), never sent
    to the host route. Once per program run (core/arena_prog_run.mojo `metric_slots_run_words`, the one body every
    metric, score and fold score runs through)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return List[Int]()
    var scope = resident_active()
    if scope == MEMBER_SCOPE_NONE or count <= 0:
        return List[Int]()
    var floor = _floor_of(scope)
    if floor < 0:
        return List[Int]()
    var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addresses_at)
    var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes_at)
    var slots = List[Int]()
    var store = Optional[EntryRef]()
    for i in range(count):  # driver-loop: over the program's buffer inputs (a handful)
        if sizes[unsafe_offset=i] < max(floor, 1) or addresses[unsafe_offset=i] == 0:
            continue
        if not store:
            store = Optional[EntryRef](_metric_store(program))  # once per run
        # KEPT ON SECOND SIGHT: a metric's inputs include per-call temporaries (a fold's predictions) whose words
        # never come back; caching each would cost a put and device memory until the close for nothing. So an input
        # is put only when its address comes back with the same words (the second run of the same y_true, X or
        # weights); its first run reads it from the host as before. A KEPT CONVERSION of a caller's buffer
        # (`resident_conversion`: the admission's float32 copy of a float64, integer or column-major array) is the
        # caller's buffer by rule, its address the scope's until the close: it is put on first sight. Same words
        # either way: the same bits
        var owned = False
        var state = _settle(scope, addresses[unsafe_offset=i], sizes[unsafe_offset=i], True, floor, owned)
        if state == _SETTLE_NO or (state != _SETTLE_SAME and not owned):
            continue
        var put = arena_scope_store_put(scope, store.value(), ARENA_PREFIX_X_PREP, addresses[unsafe_offset=i], sizes[unsafe_offset=i],
                                        RESIDENT_LENT_PIN)
        if put.store_id < 0:
            continue
        if len(slots) == 0:
            slots = List[Int](length=count, fill=-1)
        slots[i] = put.store_id
    return slots^


def resident_stats(scope_given: Int) raises -> List[ArenaCacheCounts]:
    """Each cache's (prefix, uploads, hits) of scope `scope_given` (-1: the calling thread's open scope); empty with
    no scope. The old block's `resident.stats()`."""
    var scope = resident_active() if scope_given < 0 else scope_given
    if scope == MEMBER_SCOPE_NONE:
        return List[ArenaCacheCounts]()
    return arena_scope_stats(scope)
