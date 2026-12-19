# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CORE'S ONCE-PER-PROCESS SETUP, before any device context.

What it does:

* AMD: bound MAX's device memory manager to 1 GiB per process (`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE`), unless
  the caller set it (their value wins). MAX's default reserves 90 % of FREE VRAM in every process (one 185 GB
  hipMalloc on an MI300X): each new process waited seconds for the previous one's chunk to be released and cleared
  (a fresh process 5.9 s instead of 0.78 s), and a second process on the same GPU starved, failed its allocations
  and segfaulted inside libamdhip64 (2026-10-16, amd-investigate). 1 GiB is the pool tools/gemm_remote_leg.sh
  qualified on AMD. NVIDIA and CPU keep MAX's defaults (pool-only overrides refused small CUDA allocations on NVIDIA).

TWO PLACES SET IT, the same value under the same condition (unset: the caller's value wins):

* The library choice (adapters/select/mojolearn_select.c `sel_process_setup`, SEL_AMD_MEMORY_MANAGER_BYTES), for the
  languages that open the core at run time (Python, Julia, R, MATLAB, Lean): it sets the variable BEFORE the Mojo
  runtime libraries and the core are opened, as the old Python package did (e8b04101e1^:bindings/mojolearn/
  _backend.py:2196, 2319). That order is the proven one.
* This module, on the AMD GPU library only (`--target gfx942`, TARGET_HAS_AMD_GPU), once per process, at the
  library's first use. A program that LINKS the core when it is built (Go, Rust, C++, Mojo) never passes through the
  library choice in its own process, so this is the only setting it gets; after the library choice's it changes
  nothing. With it the linked languages take the AMD library by default, as they take NVIDIA's (the one switch of
  that default: SEL_LINKED_AMD in mojolearn_select.c).

WHERE IT IS CALLED, each before that entry can make a device context:
  1. the C handshake `mojolearn_core_abi_version`: every language package calls it first (the Mojo language package
     at its first construction, call or verify); a library the CPU library opens for a device
     (core/column_forward.mojo `_open`) is asked its handshake there too;
  2. the first plan of a function (core/function_route.mojo `_plan_build`): every function call, and the verify
     commands, which are rows of the function table;
  3. the verify entries `mojolearn_verify_run` and `mojolearn_verify_multi_gpu` (capi/mojolearn_core_capi.mojo): the
     estimator verify tests of a caller that made no handshake (the one-time cross-vendor test's program
     tests/native/cross_vendor_once.mojo calls the second with none).
NOT COVERED: a C program that constructs an estimator without the handshake the header requires before any call
(mojolearn_core.h, mojolearn_core_abi_version). Its own exported value still works.

WHAT IS NOT KNOWN FROM READING: MAX's documentation does not say whether the runtime reads the variable when its
library loads or when the device memory manager is made (the runtime builds the variable's name from its setting
`memory_manager_size`, read in the code that makes the manager). No code inside a library can run before the runtime
library it depends on is loaded, so setting it here is the earliest a linked library can. The measurement that
decides it is the install checks' row `bound-hip` on the AMD machine (tools/ops/install_checks.sh, THE BOUND ROW: a
linked program started with the variable unset, the device memory it holds read from the kernel driver). The
caller's own exported value always works and always wins.

Cost: the first call takes a process-wide slot word (core/shared_slot.mojo) and, on AMD, one getenv and at most one
setenv; every later call is one slot lookup and one acquire load; the CPU, NVIDIA and Metal libraries compile it to
nothing. Thread-safe: only the thread that wins the slot word reads or writes the environment.
"""
from std.atomic import Atomic, Ordering
from std.os import getenv, setenv

from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.shared_slot import SharedSlot, shared_slot_try_lock

comptime AMD_MEMORY_MANAGER_ENV = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE"
# (the library choice sets the same number: adapters/select/mojolearn_select.c SEL_AMD_MEMORY_MANAGER_BYTES)
comptime AMD_MEMORY_MANAGER_BYTES = 1 << 30


struct _ProcessSetupWords(Defaultable, Movable):
    """Word 0: 0 until the first process_setup took it (then 1, for the process)."""
    var words: List[Int64]

    def __init__(out self):
        # side-effect free: the runtime may run it twice and keep one (core/shared_slot.mojo, first creation)
        self.words = List[Int64](length=1, fill=Int64(0))


comptime _SETUP_SLOT = SharedSlot[_ProcessSetupWords, "MojolearnProcessSetupV1", 1]


def _bound_amd_memory_manager():
    """The AMD bound: set when the caller has not set it (the caller's value wins)."""
    if String(getenv(AMD_MEMORY_MANAGER_ENV, "")).byte_length() == 0:
        _ = setenv(AMD_MEMORY_MANAGER_ENV, String(AMD_MEMORY_MANAGER_BYTES), False)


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
            return  # no slot (the runtime's table refused): the library choice's setting or the caller's stands
        _bound_amd_memory_manager()
