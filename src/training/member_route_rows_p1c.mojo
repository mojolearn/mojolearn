# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS_VENDOR ROUTE ROW (lane P1c, pass 3 wave 2, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4, 7.1 row
P1c): the member family CROSS_VENDOR (77: P1b holds 76, docs/plans/C_LIBRARY_NN_SURFACE.md section 8 "P1b and P1c
take 73 onwards", 73-75 being taken since) on this library's column (host or one GPU vendor) and numeric mode, with
NO Python and NO table a Python image publishes. The signature and meaning of core/member_route_resolve.mojo
`member_route` (as core/member_route_rows_p3rand.mojo; the wiring lane adds the dispatch lines, p1c-RESULT.md WIRING):

  p1c_route_serves(family) -> Bool                       CROSS_VENDOR (77)
  p1c_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  p1c_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` core/cross_vendor_member.mojo
                                                         `cross_vendor_member_v2`, `plan.route` the library's words

The member reads no slot of the route: it names its column's bodies at compile time (the base fold entry of its
column: core/cross_vendor_member.mojo `cross_fold_entry`). Both columns, both modes. Its work word is 0: no member
call of this family holds the device-work lock (a Coordinator's run waits on the network for its whole length; the
fold entry it calls takes the device context of its own column as the door's call does).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_CROSS_VENDOR, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from training.cross_vendor_member import cross_vendor_member_v2

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime P1C_ROUTE_FAMILIES = "CrossVendor (77)"


def p1c_route_serves(family: Int) -> Bool:
    """Whether `p1c_route` routes `family` (on either column): CROSS_VENDOR."""
    return family == MEMBER_FAMILY_CROSS_VENDOR


def p1c_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not p1c_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + P1C_ROUTE_FAMILIES + ")")
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    return String("")


def p1c_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a CROSS_VENDOR member on this library's column: `plan.family`, `plan.member` (the family's entry,
    capabilities 0: the caller asks; work word 0), `plan.route` (the library's mode and vendor). Raises
    `p1c_route_refusal`'s words otherwise."""
    var refusal = p1c_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    plan.route = route
    plan.member = MemberRef(EntryRef(cross_vendor_member_v2, 0), 0)
    return plan^
