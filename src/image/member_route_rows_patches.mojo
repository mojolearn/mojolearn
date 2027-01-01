# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE IMAGE_FEATURES FAMILY (lane w742, 2026-12-23): PatchExtractor (image/patches_member.mojo) on the
library's own column, the form of signal/member_route_rows_new_csp.mojo. Its dispatch lines are in
core/member_route_resolve.mojo and capi/split/unit_image.mojo (the unit tools/ops/capi_units.json gives this file).

THE ROW: the member entry's instance of the column, named at compile time: `patches_member_v1[False]` on the CPU column
(image/host/patches_host.mojo), `[True]` on a GPU column (image/patches_device.mojo, on the image family's process
context). The member reads no slot of the route. A host build never elaborates the device instance.

COST: a few word writes, once per member construction; serial by nature."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_family_image_features import MEMBER_FAMILY_IMAGE_FEATURES
from core.member_route_rows import member_route_row_device
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from image.patches_member import patches_member_v1

#: The families this file routes, for the resolver's refusal words.
comptime PATCHES_ROUTE_FAMILIES = "ImageFeatures (PatchExtractor)"


def patches_route_serves(family: Int) -> Bool:
    """Whether `patches_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_IMAGE_FEATURES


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
    if not patches_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + PATCHES_ROUTE_FAMILIES)
    return String("")


def patches_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a PatchExtractor on this library's column; raises the request rule's words otherwise. Once per
    state, at its construction."""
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
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        plan.member = MemberRef(EntryRef(patches_member_v1[False], 0), 0)
    else:
        plan.member = MemberRef(EntryRef(patches_member_v1[True], 0), 0)
    plan.route = route
    return plan^
