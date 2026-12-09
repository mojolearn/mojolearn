# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CORE'S ONCE-PER-PROCESS SETUP, before any device context (lane lost-mechanisms, 2026-12-09; audit 2026-12-09).

What it guards:

* AMD: bound MAX's device memory manager to 1 GiB per process (`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE`), unless
  the caller set it (their value wins). MAX's default reserves 90 % of FREE VRAM in every process (one 185 GB
  hipMalloc on an MI300X): each new process waited seconds for the previous one's chunk to be released and cleared
  (a fresh process 5.9 s instead of 0.78 s), and a second process on the same GPU starved, failed its allocations
  and segfaulted inside libamdhip64 (2026-10-16, amd-investigate). 1 GiB is the pool tools/gemm_remote_leg.sh
  qualified on AMD. NVIDIA and CPU keep MAX's defaults (pool-only overrides refused small CUDA allocations on NVIDIA).

WHERE IT IS SET, AND WHY HERE IS ONLY THE CHECK (audit of lane lost-mechanisms). The old Python package set it in
`_backend.py` `_bound_amd_memory_manager` (`os.environ.setdefault`, on Linux when /dev/kfd existed), called first in
`select()`, BEFORE any binding was imported: so before the Mojo runtime libraries and the compiled code were loaded
(e8b04101e1^:bindings/mojolearn/_backend.py:2196, 2319). MAX's documentation does not say whether the runtime reads
the variable when its library loads or when a DeviceContext is made, so the old ordering is kept: the variable is set
BEFORE the core library is opened, by the one place every run-time loader passes through, the selector
(adapters/select/mojolearn_select.c `sel_process_setup`: Python, Julia, MATLAB and Lean call it before they open the
Mojo runtime and the core library). The adapters that LINK the core (R, Rust, Go, C++) and the Mojo adapter (the core
compiled into the program) load the runtime with the process, so only the user's environment can come first there.

This module is the core's half: on the AMD GPU library only (`--target gfx942`, TARGET_HAS_AMD_GPU), once per
process, from the C handshake `mojolearn_core_abi_version` (every adapter calls it first) and from the Mojo adapter's
first construction, call or verify: when the variable is still unset it sets it (effective if the runtime reads it at
the first DeviceContext) and says in words on stderr that the library was loaded without it, so the user exports it.

Cost: the first call takes a process-wide slot word (core/shared_slot.mojo) and, on AMD, one getenv; every later call
is one slot lookup and one acquire load (audit2-core: was a failed compare-and-swap); the CPU, NVIDIA and Metal libraries compile it to nothing.
Thread-safe: only the thread that wins the slot word reads or writes the environment.
"""
from std.atomic import Atomic, Ordering
from std.os import getenv, setenv
from std.sys import stderr

from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.shared_slot import SharedSlot, shared_slot_try_lock

comptime AMD_MEMORY_MANAGER_ENV = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE"
comptime AMD_MEMORY_MANAGER_BYTES = 1 << 30


struct _ProcessSetupWords(Defaultable, Movable):
    """Word 0: 0 until the first process_setup took it (then 1, for the process)."""
    var words: List[Int64]

    def __init__(out self):
        # side-effect free: the runtime may run it twice and keep one (core/shared_slot.mojo, first creation)
        self.words = List[Int64](length=1, fill=Int64(0))


comptime _SETUP_SLOT = SharedSlot[_ProcessSetupWords, "MojolearnProcessSetupV1", 1]


def _bound_amd_memory_manager():
    """The AMD bound: set when unset, and say so (the loader should have set it before the library was opened)."""
    if String(getenv(AMD_MEMORY_MANAGER_ENV, "")).byte_length() == 0:
        _ = setenv(AMD_MEMORY_MANAGER_ENV, String(AMD_MEMORY_MANAGER_BYTES), False)
        print("mojolearn: " + AMD_MEMORY_MANAGER_ENV + " was not set when the AMD library was loaded; it is set to "
              + String(AMD_MEMORY_MANAGER_BYTES) + " now. Export " + AMD_MEMORY_MANAGER_ENV + "="
              + String(AMD_MEMORY_MANAGER_BYTES) + " before starting the process (or load Mojolearn through an adapter "
              + "that selects its library at run time): without it MAX may reserve 90 % of free GPU memory per process, "
              + "which makes a new process slow to start and a second process on the same GPU fail.", file=stderr)


def process_setup():
    """Once per process, before the first DeviceContext (see the module docstring)."""
    comptime if TARGET_HAS_AMD_GPU:
        try:
            var slot = _SETUP_SLOT.get_or_create_ptr()
            var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].words.unsafe_ptr())
            # audit2-core (2026-12-09): every call after the first is one acquire load of the taken word (was a failed
            # compare-and-swap per call: a locked write-intent on the word's cache line, bounced between threads that
            # call a function or construct at once); the CAS stays only for the first callers
            if Atomic.load[ordering=Ordering.ACQUIRE](word) != 0:
                return
            if not shared_slot_try_lock(word):
                return  # an earlier call (any thread, any library of this process) did it; the word stays taken
        except:
            return  # no slot (the runtime's table refused): the selector's setting stands; never a second writer
        _bound_amd_memory_manager()
