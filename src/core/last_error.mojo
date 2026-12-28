# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The C library's last refusal text, PER CALLING THREAD: the slot, its store and its read (capi/mojolearn_core.h
`mojolearn_core_last_error`; lane CAPI, 2026-12-05). Lane final-core (wave 6, meta-cross's compile risk): moved here
unchanged from capi/capi_error.mojo so a core module (core/column_forward.mojo: the forwarded clone / free keep the
calling thread's refusal) imports nothing from the C layer. What stays in capi/capi_error.mojo is the C layer's part:
the class words and `capi_error_set`, which classes a text and then stores it here.

Why per thread and not per handle: a refusal at `mojolearn_member_new` has no handle yet, and a C caller
expects the errno / dlerror pattern (the text of the last failed call on this thread). Mojo has no
thread-local storage in its standard library, so the texts live in ONE process-wide slot keyed by the
thread's `pthread_self` word (core/operation_lock.mojo reads it the same way), under the slot's lock word.

Cost: only the REFUSAL path and the reader touch the slot (a lock, a scan of the threads that refused, one
String store); the success path of every function touches nothing here. The table holds at most
`LAST_ERROR_THREADS` threads; past that, a new thread takes the entry a multiplicative hash of its thread word names
(an old thread's text is then lost, never another thread's text shown as its own: the entry's thread word is
rewritten with it).

The slot's name is the library's own (`MojolearnCapiLastErrorV1`, its layout unchanged by the move): no Python image
names it, so loading this library beside one shares nothing through it; every C library of one process (the GPU
column's, the CPU column's, an identical one beside a fast one) shares it, which is what a forwarded call's refusal
relies on. Serial by nature: one short critical section per refusal; nothing to split.
"""
from std.ffi import external_call
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime LAST_ERROR_THREADS = 256


struct CapiErrors(Defaultable, Movable):
    """Thread words and their last refusal texts (parallel lists), and the lock word."""
    var lock: List[Int64]
    var threads: List[Int]
    var texts: List[String]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.threads = List[Int]()
        self.texts = List[String]()


comptime CAPI_ERRORS = SharedSlot[CapiErrors, "MojolearnCapiLastErrorV1", 1]


def _thread_word() -> Int:
    return Int(external_call["pthread_self", UInt]())


def last_error_store(var text: String):
    """Keep `text` AS GIVEN as this thread's last refusal (the C layer's `capi_error_set` classes it first; a kept
    refusal put back after a forwarded call is stored as it was read). Never raises (it runs on every refusal path)."""
    try:
        var slot = CAPI_ERRORS.get_or_create_ptr()
        var me = _thread_word()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        var at = -1
        for i in range(len(slot[].threads)):  # small-loop(the threads that refused, at most LAST_ERROR_THREADS)
            if slot[].threads[i] == me:
                at = i
                break
        if at < 0 and len(slot[].threads) < LAST_ERROR_THREADS:
            slot[].threads.append(me)
            slot[].texts.append(text^)
        else:
            if at < 0:
                # lane leftovers-a (concurrency latent item): a thread word is an aligned address (pthread_t is a
                # pointer on macOS, a page-aligned TCB address on Linux), so `word % 256` was 0 for every thread and
                # each new thread past the table's size evicted entry 0 only. A multiplicative hash of the word's
                # bits spreads them over the whole table.
                at = Int((UInt64(me) * UInt64(0x9E3779B97F4A7C15)) >> 56) % LAST_ERROR_THREADS
            slot[].threads[at] = me
            slot[].texts[at] = text^
        shared_slot_unlock(word)
    except:
        pass


def last_error_get(buf: Int, cap: Int) -> Int:
    """This thread's last refusal text: its length in bytes (0: none); at most cap - 1 bytes and a NUL are
    copied to `buf` when buf != 0 and cap > 0. Never raises."""
    var length = 0
    if buf != 0 and cap > 0:
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)[unsafe_offset=0] = 0  # no text: an empty string
    try:
        var slot = CAPI_ERRORS.get_or_create_ptr()
        var me = _thread_word()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        for i in range(len(slot[].threads)):  # small-loop(the threads that refused, at most LAST_ERROR_THREADS)
            if slot[].threads[i] == me:
                var bytes = slot[].texts[i].as_bytes()
                length = len(bytes)
                if buf != 0 and cap > 0:
                    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
                    var n = length if length < cap - 1 else cap - 1
                    for k in range(n):  # small-loop(the bytes of one error text, read after a refusal)
                        dst[unsafe_offset=k] = bytes[k]
                    dst[unsafe_offset=n] = 0
                break
        shared_slot_unlock(word)
    except:
        pass
    return length
