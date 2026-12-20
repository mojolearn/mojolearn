# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

A library's ROUTE serves its own column only: the device of every member call is the library's (a state is used with
the library that made it). `device=None` (MEMBER_ROUTE_DEVICE_DEFAULT) is the library's column, as None is the
installation's device in Python. `device='cpu'` asked of a GPU library is served all the same, as the old package
served it: the GPU library's C entries forward the call to the CPU column's library beside it, and every later call of
the state it made (core/column_forward.mojo); this rule answers MEMBER_ROUTE_CPU_FORWARD_TEXT, which those entries
catch. The numeric mode is the library's: `-1` (None) is it, the library's own word is it, and `fast`
asked of an IDENTICAL library is answered by its identical kernels, on EVERY platform (ONE RULE; lane
AUDIT-CAPIDEV): `fast` is `identical` with named relaxations switched on, so the identical kernels are a valid
answer, and the product gives exactly this answer where the loaded set has no fast binaries
(bindings/mojolearn/_backend.py `fast_answer`, core/mode_answer.mojo). A loaded C library is such a set: a column's
fast kernels are its other library, which an adapter loads by name. (The Python selector skips the answer on macOS
only because every Apple wheel carries its fast set beside the identical one. Before this rule an identical C library
refused `fast` on macOS, and the CPU column, which has no fast library on any platform, refused it naming one that
does not exist.) `identical` asked of a FAST library is refused naming the identical one.

Cost: every decision here is a compile-time constant or one compare; nothing is looked up, allocated or built on
the success path (the refusal texts are built only when a request is refused).
"""
from std.sys.compile import is_defined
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
#: A library with float64 routes (fast-kernels2's matmul float64 GEMM, gemm/gemm_f64_fast.mojo): a fast GPU library
#: off Apple (no float64 on Metal). Elsewhere (an identical library, the CPU column, Apple) an array a function lists
#: both as taken and as cast from float64 is cast once at admission (core/function_call.mojo `_admit_view`).
comptime MEMBER_ROUTE_F64_OPEN = MEMBER_ROUTE_MODE == 0 and not TARGET_HAS_APPLE_GPU and not MEMBER_ROUTE_COLUMN_HOST
#: Planted fault (off in every build; tools/identity_lanes/coverage_sabotage.tsv arm device-cpu-forward-ignored, patch
#: core/sabotage/coverage_device_cpu_self.patch): a GPU library's route admits device='cpu' as its own column instead
#: of answering the forward words, and its C functions stop forwarding a call that names device='cpu'
#: (core/column_forward.mojo `column_forward_named_cpu`), so the GPU answers itself. The bits are equal by design; the
#: verify of every device='cpu' lane on a GPU column refuses it by the state's library word (core/verify_run.mojo
#: `_made`, `_roundtrip_check`), or the GPU library's own refusal of a CPU-only setting (threaded=False) stands.
comptime MEMBER_ROUTE_SABOTAGE_CPU_SELF = is_defined["MOJOLEARN_ROUTE_SABOTAGE_CPU_SELF"]()
#: A request's `device=None` / `numeric_mode=None`: the library's own.
comptime MEMBER_ROUTE_DEVICE_DEFAULT = DEVICE_INSTALL
comptime MEMBER_ROUTE_MODE_DEFAULT = -1

# THE REFUSAL TEXTS (tools/ops/gen_member_schema.py reads these one-line constants for the conformance cases: one
# source; keep each on one line).
#: device='cpu' asked of a GPU library's ROUTE (lane dev-cpu, 2026-12-09: was MEMBER_ROUTE_CPU_ELSEWHERE_TEXT, a refusal
#: telling the caller to load the CPU library itself). device='cpu' is SERVED: a GPU library's C entries forward such a
#: call whole to the CPU column's library beside it (core/column_forward.mojo), and catch these words
#: (MEMBER_ROUTE_CPU_FORWARD_MARK) on the paths that reach the route before they can know the device (a construction by
#: name, a load of a saved model, a function call, a META's nested member). A caller sees them only on a path with no C
#: entry in front of it (the Mojo API of a GPU build).
comptime MEMBER_ROUTE_CPU_FORWARD_TEXT: StaticString = "ValueError: device='cpu' runs in the CPU column's library (libmojolearn_core): a GPU library's C entries forward it there, and this call reached the GPU column's route without that forwarding; call it through the C library, or leave device=None to run on this library's device"
#: The part of MEMBER_ROUTE_CPU_FORWARD_TEXT the C root looks for in a refusal (it may arrive inside another refusal's
#: words: a META's nested member, a load).
comptime MEMBER_ROUTE_CPU_FORWARD_MARK: StaticString = "device='cpu' runs in the CPU column's library (libmojolearn_core): a GPU library's C entries forward it there"
#: numeric_mode='identical' asked of a fast library's ROUTE (lane dev-cpu-audit, 2026-12-09: was a refusal telling the
#: caller to load the identical library itself). It is SERVED: a fast GPU library's C entries forward such a call whole
#: to this column's identical library beside it (core/column_forward.mojo, target COLUMN_FORWARD_IDENTICAL), and catch
#: these words (MEMBER_ROUTE_IDENTICAL_FORWARD_MARK) on the paths that reach the route first (a construction, a load, a
#: function call). A caller sees them only on a path with no C entry in front of it (the Mojo API of a fast build).
comptime MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT: StaticString = "ValueError: numeric_mode='identical' runs in this column's identical library (libmojolearn_core_<target>_identical): a fast library's C entries forward it there, and this call reached the fast library's route without that forwarding; call it through the C library, or leave numeric_mode=None"
#: The part of MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT the C root looks for in a refusal.
comptime MEMBER_ROUTE_IDENTICAL_FORWARD_MARK: StaticString = "numeric_mode='identical' runs in this column's identical library (libmojolearn_core_<target>_identical): a fast library's C entries forward it there"
#: THE CPU LIBRARY'S ONE-DEVICE DOORS. The words by which the CPU column's library refuses a device list other than
#: (0,) at the doors of the multi-device drivers whose host form is one replay over the logical shards
#: (autograd/owned_program_member.mojo `_devices`: DistributedProgram and PartitionedProgram, opened and restored;
#: autograd/model_descriptor.mojo: a fit plan's devices, Sequential's included). The CPU library has one device, the
#: host, and those drivers keep the distributed reduction order through their logical shards there. The core
#: verify's multi-driver check reads this mark (core/verify_run.mojo `_multi_driver_check`): on the CPU column a
#: driver behind such a door has no two-rank form to run.
comptime MEMBER_ROUTE_HOST_ONE_DEVICE_MARK: StaticString = "CPU replay uses devices=(0,)"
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
        comptime if MEMBER_ROUTE_SABOTAGE_CPU_SELF:
            return String("")  # PLANTED FAULT (off in every build): this GPU library serves device='cpu' itself
        return String(MEMBER_ROUTE_CPU_FORWARD_TEXT)  # served: the C entry forwards it (the constant's note)
    return "ValueError: device must be 'gpu', 'cpu' or None, got device code " + String(device)


def member_route_mode_refusal(mode: Int) -> String:
    """The refusal of a request's numeric mode on this library, "" when it runs (module note: None and the
    library's own mode; `fast` on an identical library is answered by its identical kernels, on every platform)."""
    if mode == MEMBER_ROUTE_MODE_DEFAULT or mode == MEMBER_ROUTE_MODE:
        return String("")
    if mode == 0:
        return String("")  # an identical library answers `fast` with its identical kernels (module note)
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
    """The devices this library's ROUTE serves, as bits 1 << DEVICE_* (one: its column). The C entry
    mojolearn_member_capabilities adds DEVICE_CPU on a GPU library whose CPU column's library is beside it (the
    forward, core/column_forward.mojo)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_VENDOR == 0:
        return 0
    return 1 << MEMBER_ROUTE_DEVICE


def member_route_modes_mask() -> Int:
    """The numeric modes a request may name on this library, as bits 1 << mode (1 identical, 0 fast): its own, and
    `fast` on an identical library, which its identical kernels answer (module note)."""
    var mask = 1 << MEMBER_ROUTE_MODE
    comptime if MEMBER_ROUTE_MODE == 1:
        mask |= 1
    return mask
