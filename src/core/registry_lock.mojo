# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REGISTRY LOCK: one lock per process-wide FAMILY registry (lane lock-device, 2026-12-09; wave 6, the lock order
of core/process_lock.mojo extended per family).

WHY. The process lock (core/process_lock.mojo) serialises every C call that names a state of a kind WITHOUT
MEMBER_GIL_FREE, for the WHOLE call (its host work and its device work). The old package released its lock (the GIL)
around that work, so two models of such a kind ran at once (AGENTS.md "No refactor adds cost on a hot path": "a lock
held where the old code released it"). The process lock cannot be given back inside the call (every device-work section
sits below `member_call` / `function_call_body`: giving it back there and retaking it inside the device hold reverses
the lock order). The fix is per family: every process-wide registry a kind's member operations reach gets ITS OWN lock,
held around exactly the registry's reads and writes, and the kind is marked MEMBER_GIL_FREE, so its C calls take no
process-wide lock at all.

ONE LOCK ORDER FOR THE CORE (never upward):
  1. the adapter's per-state lock (outside the core; one state, one thread);
  2. the process lock (core/process_lock.mojo, a public C entry; not taken at all for a GIL_FREE kind);
  2b. a state's own lock (core/process_lock.mojo TWO-STATE CALLS: alone for a one-state call of a MEMBER_STATE_LOCKED
     kind, or after the process lock in ascending handle order);
  3. the device-work lock (core/device_work_lock.mojo, `member_call` / `function_call_body` / a published GPU entry);
  4. a family registry lock (this module) or a store's spin word (core/shared_slot.mojo `shared_slot_lock`): a LEAF.
A registry lock is held for one registry step (an insert, a pop, a lookup that copies a lease) and nothing is called
under it that takes any lock of levels 2, 2b or 3, launches a kernel or waits on a device: no device work, no kernel, no
member call, no process-lock take. So no path takes the locks out of order, and two registry locks are never nested.

WHAT IT IS. A POSIX mutex in a heap buffer the registry owns (`RegistryLock.words`, sized once, never resized: its
address never moves for the life of the registry, which is a process-lifetime named slot). A waiter BLOCKS (the holder
may be preempted for longer than a spin would be worth). Not re-entrant: a registry step never re-enters its registry.

COST: an uncontended take is ONE atomic operation (the mutex compare-exchange); the give one store and the release.
Taken once per registry step, never per row, per element or inside a kernel loop.

Serial by nature: what it guards is one registry's bookkeeping (a dictionary step); the work on an entry runs outside it,
on a lease (a reference-counted copy of the entry) the step handed out.
"""
from std.ffi import c_int, external_call

#: pthread_mutex_t is 40 bytes on Linux x86_64, 48 on Linux aarch64, 64 on macOS; 16 words hold every one, 8-byte
#: aligned (the List's buffer).
comptime _MUTEX_WORDS = 16


struct RegistryLock(Defaultable, Movable):
    """A registry's own lock: put it in the registry struct (a field) and take it with `RegistryHold(lock.at())`."""

    #: the mutex words; sized once, never resized (the address is stable for the registry's life)
    var words: List[Int64]

    def __init__(out self):
        # core/shared_slot.mojo FIRST CREATION: a registry's value may be built more than once concurrently and a loser
        # destroyed. Building one is side-effect free besides its own buffer: a default mutex never locked holds no
        # resource on Linux or macOS, so dropping a loser's buffer leaks nothing.
        self.words = List[Int64](length=_MUTEX_WORDS, fill=Int64(0))
        _ = external_call["pthread_mutex_init", c_int](Int(self.words.unsafe_ptr()), 0)

    @always_inline
    def at(self) -> Int:
        """The mutex's address (stable for the registry's life)."""
        return Int(self.words.unsafe_ptr())


@always_inline
def registry_lock_take(at: Int):
    """Take the registry lock at `at` (blocks while another thread holds it). Not re-entrant."""
    _ = external_call["pthread_mutex_lock", c_int](at)


@always_inline
def registry_lock_give(at: Int):
    """Give back the registry lock at `at`."""
    _ = external_call["pthread_mutex_unlock", c_int](at)


struct RegistryHold(Movable):
    """A registry lock held from construction to `give()` (or to its destruction on a raising path). Name it again
    AFTER the registry step (`hold.give()`): Mojo destroys a value at its last named use, so a hold never named again
    would be given back at once (AGENTS.md part 6). That holds PER PATH: on every branch (each early `return` and
    each `raise` built from registry data included) the hold is named after that branch's last registry read or
    write, or that branch runs its step unlocked (lock-audit, 2026-12-10)."""

    var at: Int

    @always_inline
    def __init__(out self, at: Int):
        registry_lock_take(at)
        self.at = at

    @always_inline
    def give(mut self):
        if self.at != 0:
            registry_lock_give(self.at)
            self.at = 0

    @always_inline
    def __del__(deinit self):
        if self.at != 0:
            registry_lock_give(self.at)
