# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One process-wide word that serializes GPU-route work started on different
caller threads with no interpreter lock held (lane tfix3-c, 2026-12-06).

WHY. Every GPU image runs ONE process-lifetime DeviceContext per binding
(core/neural_context.mojo `process_ctx`: a context per call exhausts Metal
command queues), so two threads that each run a GPU-route operation enqueue on
the same context at the same time. A member kind with `MEMBER_GIL_FREE` (Ridge,
LinearRegression, ...; core/member_abi.mojo, THE GIL RULE) is fitted with the
GIL released (bindings/msel_member_units_door.mojo `_fit_one`), and the GIL was
what kept such threads apart. The kind's own trace says it: "On a GPU route the
callers run one worker (several threads enqueueing on one device context is
not proven)" (glm/linear_member.mojo, MEMBER_OP_CAPABILITIES). Four Python
threads each running GridSearchCV(Ridge()).fit on the Apple GPU segfaulted in
Metal's command-buffer completion (`MTLResourceListChunkFreeEntries` from
`IOGPUMetalCommandBufferStorageDealloc`): a resource list of one shared queue
released twice (test_msel_search_repeat_threads, build eb50b8afd9).

THE RULE. A caller that releases the GIL around a GPU-route operation it runs
for one public call holds this word for that operation: it takes the word
AFTER releasing the GIL and gives it back BEFORE taking the GIL again, so a
waiter never holds the GIL (`shared_slot_wait_lock`'s contract) and the holder
never changes its GIL state while it holds the word. Host-route operations do
not take it (their state has its own locks). The word is taken once per public
operation, never inside a member's own loops: nested member calls of the same
operation (the search RUN's candidates and folds) run under the one hold, so
the word is not re-entrant and must never be taken by them.

HOLDERS (lane TFIX4, 2026-12-06: the msel fit alone was not enough; four
search threads then crashed in the fold check of the GPU base binding,
test_msel_search_repeat_threads at 77389f4a07): the msel one-fit door
(bindings/msel_member_units_door.mojo), the base helper wrappers on a GPU
entry (bindings/base_helpers_released_unpack.mojo), the GPU base binding's
device helpers (bindings/hotpath_device_door.mojo) and the causal doors'
member fits on a GPU route (bindings/causal_dr_door.mojo, causal_ipw_door,
causal_uplift_door). Each pairs `device_work_take` with `device_work_give`
on every exit.

Serial by nature: one device queue per binding is the resource it guards.
"""
from core.shared_slot import SharedSlot, shared_slot_wait_lock, shared_slot_unlock


struct DeviceWorkLock(Defaultable, Movable):
    #: the lock word (0 free, 1 held)
    var lock: List[Int64]

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _DEVICE_WORK = SharedSlot[DeviceWorkLock, "MojolearnDeviceWorkLockV1"]


def device_work_word_address() raises -> Int:
    """The address of the process's device-work lock word (created on first
    use and kept for the process; one slot lookup). A caller reads it once,
    with the GIL held, and hands the address to its GIL-free part."""
    var slot = _DEVICE_WORK.get_or_create_ptr()
    return Int(slot[].lock.unsafe_ptr())


def device_work_address_for(vendor: Int) raises -> Int:
    """`device_work_word_address()` for work on a GPU vendor's image
    (vendor 1 Metal, 2 CUDA, 3 HIP), 0 for the CPU (vendor 0): host work takes
    nothing (THE RULE). Read with the GIL held, before the release."""
    if vendor == 0:
        return 0
    return device_work_word_address()


@always_inline
def device_work_take(at: Int):
    """Wait for and take the word at `at` (0: nothing to take, a host route).
    Called AFTER the GIL was released (THE RULE); every take is paired with a
    `device_work_give` on every exit, the raising one included."""
    if at == 0:
        return
    shared_slot_wait_lock(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at))


@always_inline
def device_work_give(at: Int):
    """Give back the word `device_work_take(at)` took (0: nothing), BEFORE the
    GIL is taken again."""
    if at == 0:
        return
    shared_slot_unlock(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at))
