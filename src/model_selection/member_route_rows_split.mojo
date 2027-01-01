# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLIT ROUTE ROW (lane N-SPLIT, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.0): the member
family SPLIT (57) on this library's column (host or one GPU vendor) and numeric mode, with NO Python and NO table a
Python image publishes. The signature and meaning of core/member_route_resolve.mojo `member_route` (fam2-common.md:58-63,
as core/member_route_rows_meta.mojo; the wiring lane adds the dispatch lines, RESULT "WIRING LINES"):

  split_route_serves(family) -> Bool                       SPLIT (57)
  split_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  split_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` the SPLIT member entry
                                                           (core/split_member.mojo `split_member_v2`), `plan.route` the
                                                           library's mode and vendor words

The member reads no slot of the route: its kernels are the model-selection helpers and the x_metrics program runner,
which its state's spec names at NEW from lane E0's row (core/member_route_rows_meta.mojo `meta_route_entries().split`:
msel_helpers_host_v1 / msel_helpers_device_v1 and metrics_program_host_v1 / _device_v1 of this column, compile-time
names), the entries the Python split door connects on the same column. Both columns, both modes (the one mode rule of
core/member_route_rule.mojo: an identical library answers `fast` with its identical entries).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SPLIT, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from model_selection.split_member import split_member_v2

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime SPLIT_ROUTE_FAMILIES = "Split (57)"


def split_route_serves(family: Int) -> Bool:
    """Whether `split_route` routes `family` (on either column): SPLIT only."""
    return family == MEMBER_FAMILY_SPLIT


def split_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not split_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + SPLIT_ROUTE_FAMILIES + ")")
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


def split_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a SPLIT member on this library's column: `plan.family`, `plan.member` (split_member_v2,
    capabilities 0: the caller asks), `plan.route` (the library's mode and vendor). Raises `split_route_refusal`'s
    words otherwise."""
    var refusal = split_route_refusal(family, device, mode, vendor)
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
    plan.member = MemberRef(EntryRef(split_member_v2, 0), 0)
    return plan^
