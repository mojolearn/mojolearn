# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A REFUSED CALL WAS (lane w1212, 2026-12-31): beside a thread's last refusal text (core/last_error.mojo), the function
or the class and method the caller had called, as numbers of the schema. The refusal's reader
(capi/mojolearn_core_capi.mojo mojolearn_core_last_error_result) names them as the RESULT's "operation" and looks for the
argument among the names of theirs, since most refusals say only what is wrong with the argument.

Written by the C entry that is about to answer a refusal, never by a call that succeeds; forgotten by the next refusal of the
thread (capi/capi_error.mojo `capi_error_set`), so what stands here is of the text that stands there. The text put back after
a forwarded clone or free (core/column_forward.mojo) comes back without it, and its operation is read from its words.

One process-wide slot, as the texts have: a call forwarded to the library beside this one is written by whichever library
answered last, and the schema's numbers are one table for both. At most ORIGIN_THREADS threads; one past them takes the
entry of another, whose refusal is then read without its operation, never with another thread's. A call that succeeds writes
nothing here. Serial by nature: one short critical section per refusal.

State: the slot. Unsafe memory operations: the lock word's address, as core/last_error.mojo's."""
from core.last_error import _thread_word
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime ORIGIN_THREADS = 256

#: what was called: a function (`index` its id), a class made or set (`index` its schema row), a method of a class
#: (`operation` its member operation, `query` its query, or its fit_output for a fit)
comptime ORIGIN_NONE = 0
comptime ORIGIN_FUNCTION = 1
comptime ORIGIN_CLASS = 2
comptime ORIGIN_METHOD = 3


struct ErrorOrigin(Copyable, Movable):
    """One refused call (ORIGIN_*)."""
    var form: Int
    var index: Int
    var operation: Int
    var query: Int

    def __init__(out self, form: Int, index: Int, operation: Int, query: Int):
        self.form = form
        self.index = index
        self.operation = operation
        self.query = query


struct ErrorOrigins(Defaultable, Movable):
    """Thread words and what each thread's last refusal was of (parallel lists), and the lock word."""
    var lock: List[Int64]
    var threads: List[Int]
    var origins: List[ErrorOrigin]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.threads = List[Int]()
        self.origins = List[ErrorOrigin]()


comptime _ORIGINS = SharedSlot[ErrorOrigins, "MojolearnCapiErrorOriginV1", 1]


def error_origin_set(origin: ErrorOrigin):
    """Keep what this thread's refusal was of (ORIGIN_NONE forgets it). Never raises: it runs on refusal paths."""
    try:
        var slot = _ORIGINS.get_or_create_ptr()
        var me = _thread_word()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        var at = -1
        for i in range(len(slot[].threads)):  # small-loop(the threads that refused, at most ORIGIN_THREADS)
            if slot[].threads[i] == me:
                at = i
                break
        if at >= 0:
            slot[].origins[at] = origin.copy()
        elif origin.form != ORIGIN_NONE:
            if len(slot[].threads) < ORIGIN_THREADS:
                slot[].threads.append(me)
                slot[].origins.append(origin.copy())
            else:  # (full: the entry core/last_error.mojo's hash of the thread word names, as the texts' table)
                at = Int((UInt64(me) * UInt64(0x9E3779B97F4A7C15)) >> 56) % ORIGIN_THREADS
                slot[].threads[at] = me
                slot[].origins[at] = origin.copy()
        shared_slot_unlock(word)
    except:
        pass


def error_origin_get() -> ErrorOrigin:
    """What this thread's last refusal was of; form ORIGIN_NONE where it is not known. Never raises."""
    var found = ErrorOrigin(ORIGIN_NONE, 0, 0, 0)
    try:
        var slot = _ORIGINS.get_or_create_ptr()
        var me = _thread_word()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        for i in range(len(slot[].threads)):  # small-loop(the threads that refused, at most ORIGIN_THREADS)
            if slot[].threads[i] == me:
                found = slot[].origins[i].copy()
                break
        shared_slot_unlock(word)
    except:
        pass
    return found^
