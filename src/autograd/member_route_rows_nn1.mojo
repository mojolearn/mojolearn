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
autograd/session_member.mojo `session_member_v2`, capabilities 0, and its `DeviceRoute`). The route's `second`, `third`
and `fourth` are the member's own parts (audit w981a; autograd/session_parts.mojo: a Program's methods, its fits, the
owned programs), resolved here once per construction and called through the state's plan. The member and its parts run
the session (autograd/ops_api.mojo `OpsSession`) on this column's executor themselves, chosen at compile time
(`comptime if MEMBER_ROUTE_COLUMN_HOST`: HostExec / OPS_HOST, else DeviceExec / OPS_DEVICE). FAST: one library per
mode; the session's operations are the same entries in a fast build (the session store is named per mode,
autograd/ops_api.mojo `_OPS_NAME`); an identical library answers `fast` with its identical kernels
(core/member_route_rule.mojo).

Cost: resolution is a metadata operation per construction (compile-time names, a few word writes). No state of its
own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# NnSession's member entry is the program runtime's own face: the nn stack's, through its seam (sub-lane
# split-stack-nn: autograd/seam_nnrt_entries.mojo, once per route; the same pointer in the single library)
from autograd.session_words import SESSION_FAMILY
from autograd.seam_nnrt_entries import (
    nnrt_entry_session_member, nnrt_entry_session_program, nnrt_entry_session_fit, nnrt_entry_session_owned,
)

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
    # the member's parts (autograd/session_parts.mojo): held by the state from here, never asked for again
    route.second = EntryRef(nnrt_entry_session_program(), 0)
    route.has_second = True
    route.third = EntryRef(nnrt_entry_session_fit(), 0)
    route.has_third = True
    route.fourth = EntryRef(nnrt_entry_session_owned(), 0)
    route.has_fourth = True
    plan.member = MemberRef(EntryRef(nnrt_entry_session_member(), 0), 0)
    plan.route = route
    return plan^
