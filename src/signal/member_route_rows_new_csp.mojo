# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE SIGNAL_SPATIAL FAMILY IN CORE (lane new-csp, 2026-12-06): CSP and SPoC (core/csp_member.mojo) on
the library's own column, with NO Python. The wiring lane adds the two dispatch lines to
core/member_route_resolve.mojo `member_route` (WIRING LINES of ~/mojolearn-evidence/briefs-20261206/new-csp-RESULT.md):

    if signal_spatial_route_serves(family):
        return signal_spatial_route(family, device, mode, vendor)

and the family number MEMBER_FAMILY_SIGNAL_SPATIAL to core/member_families.mojo (a new number the wiring lane picks).

THE ROW: the member entry's instance of the column, named at compile time: `csp_member_v1[False]` on the CPU column
(the host runs, signal/host/csp_host.mojo), `csp_member_v1[True]` on a GPU column (the device runs on the signal
family's process context, signal/device/csp_device.mojo). The entry needs no kernel table from the route: its
kernels are its own launches and the existing solvers it calls by name, so `route.entry` is unresolved and
`route.flags` 0. A host build never elaborates the device instance (`comptime if MEMBER_ROUTE_COLUMN_HOST`).

COST (AGENTS.md "Care"): resolution is a few word writes, once per member construction; serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SIGNAL_SPATIAL
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from signal.csp_member import csp_member_v1

#: The families this file routes, for the resolver's refusal words.
comptime SIGNAL_SPATIAL_ROUTE_FAMILIES = "SignalSpatial (CSP, SPoC, Xdawn)"


def signal_spatial_route_serves(family: Int) -> Bool:
    """Whether `signal_spatial_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_SIGNAL_SPATIAL


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule (core/member_route_rule.mojo), in `member_route_refusal`'s order: device, vendor, mode; then
    a family this file does not route. "" when routed."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not signal_spatial_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + SIGNAL_SPATIAL_ROUTE_FAMILIES)
    return String("")


def signal_spatial_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a CSP / SPoC member on this library's column: `plan.family`, `plan.member` (the entry's column
    instance) and `plan.route` (the library's device, mode and vendor words). Raises the request rule's words
    otherwise. Once per state, at its construction."""
    var refusal = _refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.flags = 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        plan.member = MemberRef(EntryRef(csp_member_v1[False], 0), 0)
    else:
        plan.member = MemberRef(EntryRef(csp_member_v1[True], 0), 0)
    plan.route = route
    return plan^
