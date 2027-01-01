# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE LINEAR_EXT FAMILY (lane w550-a4, 2026-12-20): OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV,
MultiTaskElasticNet, MultiTaskLasso, their CV forms, RANSACRegressor and TheilSenRegressor (x_linear/linext_member.mojo)
on the library's own column, with NO Python. Its dispatch lines are in core/member_route_resolve.mojo `member_route` and
capi/split/unit_linear.mojo `_route` (the unit tools/ops/capi_units.json gives this file).

THE ROW: the member entry's instance of the column, named at compile time: `linext_member_v1[False]` on the CPU column
(the host column, x_linear/linext_host.mojo), `linext_member_v1[True]` on a GPU column (x_linear/linext_device.mojo on
the family's process context). The entry needs no kernel table from the route: its kernels are its own launches, so
`route.entry` is unresolved and `route.flags` 0. A host build never elaborates the device instance (`comptime if
MEMBER_ROUTE_COLUMN_HOST`). The form of signal/member_route_rows_new_csp.mojo.

COST (AGENTS.md "Care"): resolution is a few word writes, once per member construction; serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_LINEAR_EXT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from x_linear.linext_member import linext_member_v1

#: The families this file routes, for the resolver's refusal words.
comptime LINEXT_ROUTE_FAMILIES = "LinearExt (OrthogonalMatchingPursuit, MultiTask*, RANSACRegressor, TheilSenRegressor)"


def linext_route_serves(family: Int) -> Bool:
    """Whether `linext_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_LINEAR_EXT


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
    if not linext_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + LINEXT_ROUTE_FAMILIES)
    return String("")


def linext_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a LinearExt member on this library's column: `plan.family`, `plan.member` (the entry's column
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
        plan.member = MemberRef(EntryRef(linext_member_v1[False], 0), 0)
    else:
        plan.member = MemberRef(EntryRef(linext_member_v1[True], 0), 0)
    plan.route = route
    return plan^
