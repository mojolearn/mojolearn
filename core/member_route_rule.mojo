# SPDX-License-Identifier: Apache-2.0
"""THE COLUMN OF A CORE LIBRARY AND ITS REQUEST RULE (lane CAPI-DEVICES, 2026-12-06): which device, vendor and
numeric mode a binary built from core serves, and the ONE rule that admits a (device, mode, vendor) request
against it, with its refusal texts. Python-free and LIGHT: it imports no kernel table, so the schema
(core/member_schema.mojo, also compiled into the Python images) can read the mode rule without compiling any
family's kernels. The resolver with the kernel rows is core/member_route_resolve.mojo.

ONE LIBRARY PER COLUMN AND MODE, the GPU wheels' mechanism (bindings/merged_build.sh: one compile per tier
directory, `-D MOJOLEARN_NUMERIC_IDENTICAL=1` for identical and none for fast, one --target-accelerator):

    libmojolearn_core                     the CPU (host) column, identical (-D MOJOLEARN_COLUMN_CPU)
    libmojolearn_core_<target>_identical  a GPU column (metal, sm_80, sm_89, gfx942), identical
    libmojolearn_core_<target>_fast       the same GPU column, fast

A library serves its own column only: the device of every call is the library's (a state is used with the library
that made it). `device=None` (MEMBER_ROUTE_DEVICE_DEFAULT) is the library's column, as None is the installation's
device in Python. The numeric mode is the library's: `-1` (None) is it, the library's own word is it, and `fast`
asked of an IDENTICAL library is answered by the identical kernels off macOS, exactly as the Python selector
answers a per-estimator `fast` when no fast set is installed (bindings/mojolearn/_backend.py `fast_answer`,
core/mode_answer.mojo); on macOS that answer is not made (Apple has its own fast set, or refuses), so it is refused
here naming the fast library. `identical` asked of a FAST library is refused naming the identical one.

Cost: every decision here is a compile-time constant or one compare; nothing is looked up, allocated or built on
the success path (the refusal texts are built only when a request is refused).
"""
from std.sys.compile import is_defined
from std.sys.info import CompilationTarget
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU
from core.device_route import (
    DEVICE_GPU, DEVICE_CPU, DEVICE_INSTALL, DEVICE_GPU_ABSENT_TEXT, VENDOR_CPU, VENDOR_METAL, VENDOR_CUDA, VENDOR_HIP,
)
from checks.numerics import GLOBAL_NUMERIC_MODE

#: True in the CPU column's library (`-D MOJOLEARN_COLUMN_CPU`, tools/ops/capi_build.sh --target host).
comptime MEMBER_ROUTE_COLUMN_HOST = is_defined["MOJOLEARN_COLUMN_CPU"]()
#: The device every call of this library runs on (core/device_route.mojo DEVICE_*).
comptime MEMBER_ROUTE_DEVICE = DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU
#: The vendor word of this library's column (core/device_route.mojo `device_vendor_word`: 0 cpu, 1 metal,
#: 2 cuda, 3 hip). A GPU build with no accelerator target answers 0 and serves nothing on the GPU: its resolver
#: refuses (`member_route_column_refusal`).
comptime MEMBER_ROUTE_VENDOR = (
    VENDOR_CPU if MEMBER_ROUTE_COLUMN_HOST else (
        VENDOR_HIP if TARGET_HAS_AMD_GPU else (VENDOR_CUDA if TARGET_HAS_NVIDIA_GPU else (
            VENDOR_METAL if TARGET_HAS_APPLE_GPU else VENDOR_CPU))))
#: This library's numeric mode (1 identical, 0 fast).
comptime MEMBER_ROUTE_MODE = Int(GLOBAL_NUMERIC_MODE)
#: A request's `device=None` / `numeric_mode=None`: the library's own.
comptime MEMBER_ROUTE_DEVICE_DEFAULT = DEVICE_INSTALL
comptime MEMBER_ROUTE_MODE_DEFAULT = -1
#: Whether `fast` asked of an identical library is answered by the identical kernels (off macOS, as the Python
#: selector's `fast_answer`), else refused.
comptime MEMBER_ROUTE_FAST_ANSWERED = not CompilationTarget.is_macos()

# THE REFUSAL TEXTS (tools/ops/gen_member_schema.py reads these one-line constants for the conformance cases: one
# source; keep each on one line).
#: device='cpu' asked of a GPU library.
comptime MEMBER_ROUTE_CPU_ELSEWHERE_TEXT: StaticString = "ValueError: device='cpu' runs on the CPU column, and this library is a GPU column. Load libmojolearn_core (the CPU column) beside it for device='cpu', or leave device=None to run on this library's device"
#: numeric_mode='identical' asked of a fast library.
comptime MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT: StaticString = "ValueError: numeric_mode='identical' runs in the identical library of this column, and this library is its fast set. Load libmojolearn_core_<target>_identical beside it, or leave numeric_mode=None"
#: numeric_mode='fast' asked of an identical library where the identical kernels do not answer it (macOS).
comptime MEMBER_ROUTE_FAST_ELSEWHERE_TEXT: StaticString = "ValueError: this library has no fast kernels; load the fast library of this column (libmojolearn_core_<target>_fast) or use numeric_mode='identical'"
#: A GPU library built with no accelerator target.
comptime MEMBER_ROUTE_NO_TARGET_TEXT: StaticString = "RuntimeError: this core library was built for the GPU column with no accelerator target; rebuild it with tools/ops/capi_build.sh --target <metal | sm_80 | sm_89 | gfx942>"


def member_route_column_name() -> String:
    """This library's column as words, for a refusal: "cpu identical", "cuda fast", ..."""
    comptime vendor: StaticString = (
        "metal" if MEMBER_ROUTE_VENDOR == VENDOR_METAL else ("cuda" if MEMBER_ROUTE_VENDOR == VENDOR_CUDA else (
            "hip" if MEMBER_ROUTE_VENDOR == VENDOR_HIP else "cpu")))
    return String(vendor) + (String(" identical") if MEMBER_ROUTE_MODE == 1 else String(" fast"))


def member_route_device_refusal(device: Int) -> String:
    """The refusal of a request's device on this library, "" when it is served (the library's device or None).
    No state, no call; the success path builds nothing."""
    if device == MEMBER_ROUTE_DEVICE_DEFAULT or device == MEMBER_ROUTE_DEVICE:
        comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_VENDOR == 0:
            return String(MEMBER_ROUTE_NO_TARGET_TEXT)
        return String("")
    if device == DEVICE_GPU:
        return String(DEVICE_GPU_ABSENT_TEXT)
    if device == DEVICE_CPU:
        return String(MEMBER_ROUTE_CPU_ELSEWHERE_TEXT)
    return "ValueError: device must be 'gpu', 'cpu' or None, got device code " + String(device)


def member_route_mode_refusal(mode: Int) -> String:
    """The refusal of a request's numeric mode on this library, "" when it runs (module note: None and the
    library's own mode; `fast` on an identical library off macOS is answered by the identical kernels)."""
    if mode == MEMBER_ROUTE_MODE_DEFAULT or mode == MEMBER_ROUTE_MODE:
        return String("")
    if mode == 0:
        comptime if MEMBER_ROUTE_FAST_ANSWERED:
            return String("")
        return String(MEMBER_ROUTE_FAST_ELSEWHERE_TEXT)
    if mode == 1:
        return String(MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT)
    return "ValueError: numeric_mode must be fast, identical or None, got mode code " + String(mode)


def member_route_vendor_refusal(vendor: Int) -> String:
    """The refusal of a request's vendor word on this library, "" for its own (or -1: none named)."""
    if vendor == -1 or vendor == MEMBER_ROUTE_VENDOR:
        return String("")
    return ("ValueError: mojolearn core: this library is the " + member_route_column_name() + " column (vendor "
        + String(MEMBER_ROUTE_VENDOR) + "), got vendor " + String(vendor))


def member_route_devices_mask() -> Int:
    """The devices this library serves, as bits 1 << DEVICE_* (one: its column)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_VENDOR == 0:
        return 0
    return 1 << MEMBER_ROUTE_DEVICE


def member_route_modes_mask() -> Int:
    """The numeric modes a request may name on this library, as bits 1 << mode (1 identical, 0 fast): its own, and
    `fast` on an identical library where the identical kernels answer it (module note)."""
    var mask = 1 << MEMBER_ROUTE_MODE
    comptime if MEMBER_ROUTE_MODE == 1 and MEMBER_ROUTE_FAST_ANSWERED:
        mask |= 1
    return mask
