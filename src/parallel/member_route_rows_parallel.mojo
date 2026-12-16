# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARALLEL ROUTE ROW (lane P1b MULTI-GPU-REST, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4): the member
family PARALLEL (MEMBER_FAMILY_PARALLEL, the first number of the wave-2 parallel lanes) on this library's column and
numeric mode, as core/member_route_rows_split.mojo routes SPLIT (the wiring lane adds the dispatch lines to
core/member_route_resolve.mojo: WIRING of ~/mojolearn-evidence/briefs-20261207/p1b-RESULT.md):

  parallel_route_serves(family) -> Bool
  parallel_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  parallel_route(family, device, mode, vendor) -> MemberPlan  `plan.member` core/parallel_member.mojo
                                                              `parallel_member_v1`, `plan.route` the library's words

The member reads no slot of the route: its work is the wrapped estimator's own member calls (their routes are their
states'), so the row is the same on every column and mode. Cost: once per state's construction; no call, no lookup."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_PARALLEL, MEMBER_FAMILY_COUNT
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# lane wire-core2: no import of core/parallel_member.mojo (it imports the host door: a module cycle through the
# resolver); its entry is read from the late-bound leaf
from core.member_late_entry import member_late_entry

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime PARALLEL_ROUTE_FAMILIES = "Parallel (76)"


def parallel_route_serves(family: Int) -> Bool:
    """Whether `parallel_route` routes `family` (on either column): PARALLEL only."""
    return family == MEMBER_FAMILY_PARALLEL


def parallel_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order and words."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not parallel_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + PARALLEL_ROUTE_FAMILIES + ")")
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


def parallel_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a PARALLEL member on this library's column. Raises `parallel_route_refusal`'s words otherwise."""
    var refusal = parallel_route_refusal(family, device, mode, vendor)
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
    # lane wire-core2: the member entry is LATE-BOUND (core/member_late_entry.mojo: core/parallel_member.mojo calls the
    # host door, which imports the resolver, which imports this row; core/member_state_ops.mojo publishes it)
    plan.member = MemberRef(EntryRef(member_late_entry(MEMBER_FAMILY_PARALLEL, String("Parallel")), 0), 0)
    return plan^
