# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE NEURAL SESSION FAMILY (lane NN1, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8): NN_SESSION
(62: ops.Session, ops.BatchSource, ImportedProgram, GraphIR, ops.Program) on this library's column and mode, for the
C library. The wiring lane adds the two entry points to core/member_route_resolve.mojo `member_route` (and
`member_route_serves`, MEMBER_ROUTE_FAMILIES "NnSession (62)"):

    if nn1_route_serves(family):
        return _with_kind(nn1_route(family, device, mode, vendor), kind)

`nn1_route` has exactly `member_route`'s signature and meaning: the request rule of core/member_route_rule.mojo
(device, vendor, mode refusals in its words), then the filled `MemberPlan` (the member entry
autograd/session_member.mojo `session_member_v2`, capabilities 0, and its `DeviceRoute`). The member reads no entry
of the route: it runs the session (autograd/ops_api.mojo `OpsSession`) on this column's executor itself, chosen at
compile time (`comptime if MEMBER_ROUTE_COLUMN_HOST`: HostExec / OPS_HOST, else DeviceExec / OPS_DEVICE), the pair
the Python images open (sequence/model_host_dispatch.mojo:82, sequence/model_device_dispatch.mojo:147). FAST: one
library per mode; the session's operations are the same entries in a fast build (the session store is named per mode,
autograd/ops_api.mojo `_OPS_NAME`); an identical library answers `fast` with its identical kernels
(core/member_route_rule.mojo).

Cost: resolution is a metadata operation per construction (compile-time names, a few word writes). No state of its
own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.member_abi import MemberPlan, MemberRef
from core.member_families import member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# NnSession's member entry is the program runtime's own face: the nn stack's, through its seam (sub-lane
# split-stack-nn: autograd/seam_nnrt_entries.mojo, once per route; the same pointer in the single library)
from autograd.session_words import SESSION_FAMILY
from autograd.seam_nnrt_entries import nnrt_entry_session_member

#: The families this file routes, for the refusal's words.
comptime NN1_ROUTE_FAMILIES = "NnSession (62)"


def nn1_route_serves(family: Int) -> Bool:
    """Whether this file routes `family`."""
    return family == SESSION_FAMILY


def nn1_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member on this library's column (`member_route`'s meaning)."""
    if not nn1_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + NN1_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    plan.member = MemberRef(EntryRef(nnrt_entry_session_member(), 0), 0)
    plan.route = route
    return plan^
