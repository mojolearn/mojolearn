# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORK ADDRESS OF A MEMBER (lane fix-locks, 2026-12-10): the device-work lock address a state's member calls hold
(core/member_abi.mojo `member_call`: `DeviceWorkHold(member.work)`), decided ONCE per state at its route by both
resolvers (core/member_route_resolve.mojo and the split front's capi/split/front/core/member_route_resolve.mojo, which
had each kept its own copy of the four lines this module now holds: one body).

  * a Coordinator (MEMBER_FAMILY_CROSS_VENDOR): 0 (lane P1c: its run waits on the network; its device work takes the
    lock itself, core/parallel_base_entry_device.mojo);
  * a GPU column: device 0's record for a family whose context is fixed at device 0 (DEVICE_WORK_ROOT0,
    core/member_families.mojo `member_family_root0_context`), else the calling thread's device record;
  * THE CPU COLUMN (new): the table (device 0's record) for a family whose CPU-column code runs device sources on a
    shared process-lifetime CPU context (core/member_families.mojo `member_family_host_context`,
    core/device_work_lock.mojo `device_work_at_host`); 0 for every other family (host kernels, no context: nothing
    taken, as before).

Lock order: core/process_lock.mojo LOCK ORDER (level 3). Cost: one compare and at most one named-slot lookup, once per
state; nothing per call is added beyond what the GPU column's same member already pays."""
from core.device_work_lock import device_work_at, device_work_at_root0, device_work_at_host
from core.member_families import MEMBER_FAMILY_CROSS_VENDOR, member_family_root0_context, member_family_host_context
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST


def member_work_address(family: Int, vendor: Int) raises -> Int:
    """The work address of a `family` member on this library's column (`vendor`: the route's vendor word). Once per
    state, at its route (module note)."""
    return member_work_address_on[MEMBER_ROUTE_COLUMN_HOST](family, vendor)


def member_work_address_on[column_host: Bool](family: Int, vendor: Int) raises -> Int:
    """`member_work_address`'s one body with the library's column as a parameter (owed-core audit): the native check
    (checks/native_tests/lock_foreign_threads_check.mojo, built as the CPU column) reads the GPU library's CPU-route
    branch through `[False]`, which its own column never compiles; the product passes MEMBER_ROUTE_COLUMN_HOST, so
    the choice stays compile-time (no word added per state)."""
    if family == MEMBER_FAMILY_CROSS_VENDOR:
        return 0
    comptime if column_host:
        if member_family_host_context(family):
            return device_work_at_host()
        return 0
    if vendor == 0:
        # A CPU ROUTE IN A GPU LIBRARY (lane owed-core, 2026-12-10; fix-locks-AUDIT open doubt): on a GPU wheel a
        # device='cpu' request is FORWARDED whole to the CPU column's library beside it (core/column_forward.mojo), whose
        # resolver takes the branch above, so a neural CPU request there already serialises on the CPU context (the
        # process-wide device-work table, MojolearnDeviceWorkV3, is one slot for both libraries). A route of vendor 0
        # that reaches THIS library's resolver anyway (a GPU build with no accelerator target, the Mojo API of a GPU
        # build) takes the same lock as the CPU column for the same families, never 0. One compare, once per state
        if member_family_host_context(family):
            return device_work_at_host()
        return 0
    if member_family_root0_context(family):
        return device_work_at_root0(vendor)
    return device_work_at(vendor)
