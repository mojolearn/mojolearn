# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TABLE OF THE CALLER-HELD RESIDENT SCOPES, AND THE CONVERSIONS A SCOPE KEEPS (lane w1471a, 2027-01-02: moved unchanged out of
core/resident_scope.mojo, whose module note is theirs). A leaf: what an entry that converts an array of its call needs of a scope
(core/given_words.mojo), and no store, arena or member, so that the families whose entries convert do not compile those.

STATE: one process-wide slot by its name (`MojolearnResidentThreadsV3`), which every library that compiles this file shares; none of
its own. COST: core/resident_scope.mojo COST."""
from std.atomic import Atomic, Ordering
from std.collections import Dict
from std.ffi import external_call
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.abi.abi_core import MEMBER_SCOPE_NONE
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST

#: 4-byte words per whole-stamp chunk: a FIXED split (the stamp of a buffer never depends on the host's core count).
comptime RESIDENT_STAMP_CHUNK = 1 << 18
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


def _thread_scope(slot: Pointer[_ResidentThreads, MutUntrackedOrigin]) -> Int:
    """The calling thread's open scope (its key's value minus one), MEMBER_SCOPE_NONE without one."""
    var key = Atomic.load[ordering=Ordering.ACQUIRE](_table_words(slot).unsafe_offset(_KEY_AT))
    if key == 0:
        return MEMBER_SCOPE_NONE
    var mark = external_call["pthread_getspecific", Int](Int(key - 1))
    if mark == 0:
        return MEMBER_SCOPE_NONE
    return mark - 1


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
