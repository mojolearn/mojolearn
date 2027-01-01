# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE DUMMY FAMILY (lane w743, 2026-12-23): DummyClassifier and DummyRegressor (x_prep/dummy_member.mojo)
on the library's own column, with NO Python. Its dispatch lines are in core/member_route_resolve.mojo and
capi/split/unit_prepsel.mojo (the unit tools/ops/capi_units.json gives this file).

THE ROW, one for both kinds: the member entry's instance of this library's column (`dummy_member_v1[False]` the host's
cores, `[True]` its GPU), the device, mode and vendor words of the library, and no operation table: the launches are
the family's own (x_prep/dummy_member.mojo, WHERE IT RUNS).

COST (AGENTS.md "Care"): resolution is a few word writes, once per member construction; serial by nature."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_family_dummy import MEMBER_FAMILY_DUMMY
from core.member_route_rows import member_route_row_device
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from x_prep.dummy_member import dummy_member_v1

#: The families this file routes, for the resolver's refusal words.
comptime DUMMY_ROUTE_FAMILIES = "Dummy (DummyClassifier, DummyRegressor)"


def dummy_route_serves(family: Int) -> Bool:
    """Whether `dummy_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_DUMMY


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
    if not dummy_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + DUMMY_ROUTE_FAMILIES)
    return String("")


def dummy_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a Dummy member on this library's column: `plan.family`, `plan.member` and the route's device, mode
    and vendor words. Raises the request rule's words otherwise. Once per state, at its construction."""
    var refusal = _refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(MEMBER_ROUTE_VENDOR))
    route.mode = MEMBER_ROUTE_MODE
    route.vendor = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        plan.member = MemberRef(EntryRef(dummy_member_v1[False], 0), 0)
    else:
        plan.member = MemberRef(EntryRef(dummy_member_v1[True], 0), 0)
    plan.route = route
    return plan^
