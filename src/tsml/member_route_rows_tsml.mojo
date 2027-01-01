# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE TSML FAMILY (lane w1393, 2026-12-31): the six estimators of tsml/tsml_member.mojo on the library's own column. Its
dispatch lines are in core/member_route_resolve.mojo and capi/split/unit_tsml.mojo (the unit tools/ops/capi_units.json gives this file).

THE ROW, one for the six kinds and for every column: the member entry (a body of tsml/ names its column itself: formats/list_arena.mojo),
the device, mode and vendor words of the library, and no operation table.

COST (AGENTS.md "Care"): resolution is a few word writes, once per member construction; serial by nature."""
from core.abi.abi_core import MemberPlan, MemberRef
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.member_family_tsml import MEMBER_FAMILY_TSML
from core.member_route_rows import member_route_row_device
from core.member_route_rule import (
    MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from tsml.tsml_member import tsml_member_v1

#: The families this file routes, for the resolver's refusal words.
comptime TSML_ROUTE_FAMILIES = ("TimeSeries (TimeSeriesKMeans, KNeighborsTimeSeriesClassifier, Rocket, MiniRocket, MultiRocket, "
                                "LearningShapelets)")


def tsml_route_serves(family: Int) -> Bool:
    """Whether `tsml_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_TSML


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule (core/member_route_rule.mojo), in `member_route_refusal`'s order: device, vendor, mode; then a family this file
    does not route. "" when routed."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not tsml_route_serves(family):
        return (String("NotImplementedError: mojolearn core: member family ") + String(family)
            + " is not one of " + TSML_ROUTE_FAMILIES)
    return String("")


def tsml_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a TSML member on this library's column: `plan.family`, `plan.member` and the route's device, mode and vendor words.
    Raises the request rule's words otherwise. Once per state, at its construction."""
    var refusal = _refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(MEMBER_ROUTE_VENDOR))
    route.mode = MEMBER_ROUTE_MODE
    route.vendor = MEMBER_ROUTE_VENDOR
    plan.member = MemberRef(EntryRef(tsml_member_v1, 0), 0)
    plan.route = route
    return plan^
