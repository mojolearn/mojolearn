# SPDX-License-Identifier: Apache-2.0
"""WHAT A STATE RAN ON (lane P3-F9, 2026-12-06): the member-generic answer of the Python estimators'
`numeric_mode_used()` and `vendor_used()` (bindings/mojolearn/_mode.py NumericModeMixin.numeric_mode_used / vendor_used,
their native body bindings/mode_metadata_native_door.mojo `_readback`), ONCE for every estimator of every family, from
the state's ROUTE RECORD (core/device_route.mojo `DeviceRoute.mode` / `.vendor`: "the words of the image the route
resolved to, never the request"), with no family code.

  member_used(route)            the (device, vendor, mode) words the state runs on: the route's words, or, for a row
                                that leaves them unset (-1), this library's own column (core/member_route_rule.mojo):
                                a library serves its own column only, so the state can have run nowhere else
  member_used_mode_name(mode)   'identical' / 'fast'                (Python's numeric_mode_used words)
  member_used_vendor_name(v)    'cpu' / 'metal' / 'cuda' / 'hip'    (Python's vendor_used words: 'cpu' is the answer of a
                                state on the CPU route, _readback line 500; a GPU route answers its binary's vendor)

The SAME two name tables answer the process functions `numeric_mode()` / `vendor()` of the C library
(core/runtime_fn_entry.mojo), so the estimator's answer and the library's cannot disagree (the 2026-08 defect recorded in
bindings/mojolearn/_backend.py above `numeric_mode`).

As Python: the answer needs no fit (Python answers an unfitted estimator from its route too). `fast` asked of an
identical library ran on the identical kernels (core/member_route_rule.mojo): the answer is 'identical', what ran.

Cost: a read of two words of a record the caller already holds; nothing allocated except the returned name. Called once
per question, never in a loop. Python-free; imports no kernel table.
"""
from core.device_route import DeviceRoute, DEVICE_GPU, DEVICE_CPU, VENDOR_CPU, VENDOR_METAL, VENDOR_CUDA, VENDOR_HIP
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE


struct MemberUsed(ImplicitlyCopyable, Movable):
    """The column a state runs on: `device` DEVICE_GPU 0 / DEVICE_CPU 1, `vendor` VENDOR_* (0 cpu, 1 metal, 2 cuda,
    3 hip), `mode` 1 identical / 0 fast (the words of capi/mojolearn_core.h MOJOLEARN_DEVICE_* / _VENDOR_* / _MODE_*)."""
    var device: Int
    var vendor: Int
    var mode: Int

    def __init__(out self, device: Int, vendor: Int, mode: Int):
        self.device = device
        self.vendor = vendor
        self.mode = mode


def member_used(route: DeviceRoute) -> MemberUsed:
    """The (device, vendor, mode) `route` ran on (module note). A row that leaves a word unset (-1) is answered by this
    library's column, the only one it serves."""
    var vendor = route.vendor if route.vendor >= 0 else MEMBER_ROUTE_VENDOR
    var mode = route.mode if route.mode >= 0 else MEMBER_ROUTE_MODE
    var device = DEVICE_CPU if vendor == VENDOR_CPU else DEVICE_GPU
    if route.vendor < 0:
        device = MEMBER_ROUTE_DEVICE
    return MemberUsed(device, vendor, mode)


def member_used_mode_name(mode: Int) -> String:
    """Python's numeric-mode word of mode word `mode`: 'identical' (1) or 'fast' (0)."""
    return String("identical") if mode == 1 else String("fast")


def member_used_vendor_name(vendor: Int) -> String:
    """Python's vendor word of vendor word `vendor` (checks/vendor.mojo's names, and 'cpu' for the CPU column)."""
    if vendor == VENDOR_METAL:
        return String("metal")
    if vendor == VENDOR_CUDA:
        return String("cuda")
    if vendor == VENDOR_HIP:
        return String("hip")
    return String("cpu")
