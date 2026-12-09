# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CORE'S ONCE-PER-PROCESS SETUP, before any device context (lane lost-mechanisms, 2026-12-09).

`process_setup()` is called by the C library's handshake, `mojolearn_core_abi_version` (capi/mojolearn_core_capi.mojo),
which capi/mojolearn_core.h asks every adapter to call before any other call: so every adapter that loads the C
library runs it once, at load, before its first estimator or function opens a DeviceContext. No adapter sets
anything itself.

What it does:

* AMD: bound MAX's device memory manager to 1 GiB per process (`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE`), unless
  the caller set it (their value wins). MAX's default reserves 90 % of FREE VRAM in every process (one 185 GB
  hipMalloc on an MI300X): each new process waited seconds for the previous one's chunk to be released and cleared
  (a fresh process 5.9 s instead of 0.78 s), and a second process on the same GPU starved, failed its allocations
  and segfaulted inside libamdhip64 (2026-10-16, amd-investigate). 1 GiB is the pool tools/gemm_remote_leg.sh
  qualified on AMD. The old Python package set it in `_backend.py` `_bound_amd_memory_manager` (on Linux when
  /dev/kfd existed) before any binding loaded; it went with the package (e8b04101e1^). Only the AMD GPU library
  (`--target gfx942`, TARGET_HAS_AMD_GPU) does it: the CPU and NVIDIA libraries keep MAX's defaults (pool-only
  overrides refused small CUDA allocations on NVIDIA), and a CPU library opens no GPU context.

Cost: one `getenv` per handshake call (an adapter calls it once, at load); `setenv` only the first time, when the
variable is absent. Nothing on any per-call path of an estimator or a function.
"""
from std.os import getenv, setenv

from core.accelerator_target import TARGET_HAS_AMD_GPU

comptime AMD_MEMORY_MANAGER_ENV = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE"
comptime AMD_MEMORY_MANAGER_BYTES = 1 << 30


def process_setup():
    """Once per process, before the first DeviceContext (see the module docstring)."""
    comptime if TARGET_HAS_AMD_GPU:
        # read first: after the first call this is a read only (no environment write while other threads may read it)
        if String(getenv(AMD_MEMORY_MANAGER_ENV, "")).byte_length() == 0:
            _ = setenv(AMD_MEMORY_MANAGER_ENV, String(AMD_MEMORY_MANAGER_BYTES), False)
