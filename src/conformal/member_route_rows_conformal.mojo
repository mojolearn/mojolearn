# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONFORMAL ROUTE ROW (lane misc-a2, 2026-12-07; family CONFORMAL 55, misc-a-RESULT.md W-META-1): the four
conformal estimators (core/conformal_member.mojo) on this library's column, with NO Python. The signature and meaning
of core/member_route_resolve.mojo `member_route`'s rows (the wiring lane adds the dispatch lines: misc-a2-RESULT.md
WIRING W-ROUTE-2):

  conformal_route_serves(family) -> Bool                        CONFORMAL
  conformal_route_refusal(family, device, mode, vendor)         the request rule's refusal in words, or ""
  conformal_route(family, device, mode, vendor) -> MemberPlan   `plan.member` the LATE-BOUND conformal member entry,
                                                                `plan.route.entry` the column's conformal run entry

THE MEMBER ENTRY is late-bound (core/member_late_entry.mojo): core/conformal_member.mojo calls the core's host door
(the nested estimator's fit and predict), which imports the resolver, which imports this row; the construction path
publishes it (WIRING W-LATE-1). THE RUN ENTRY, named at compile time (the conformal functions' companion,
core/function_rows_f6a.mojo): conformal/host_entry.mojo `conformal_host_native_v1` on the CPU column,
conformal/native_entry.mojo `conformal_native_v1` on a GPU column: one operation, RUN of one conformal request, the
words the Python doors' `conf_run` hands its column. `identical` and `fast` run the same entry.

Cost: a metadata operation (one late-entry read under its lock), once per state's construction. Serial by nature."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from core.member_late_entry import member_late_entry
from conformal.native_abi import CONFORMAL_NATIVE_COUNT
from conformal.host_entry import conformal_host_native_v1
from conformal.native_entry import conformal_native_v1

#: The families this row routes, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime CONFORMAL_ROUTE_FAMILIES = "Conformal"


def conformal_route_serves(family: Int) -> Bool:
    """Whether `conformal_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_CONFORMAL


def conformal_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this row cannot route, or "" when it can, in the resolver's order and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not conformal_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families this row routes (" + CONFORMAL_ROUTE_FAMILIES + ")")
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


def conformal_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a CONFORMAL member on this library's column. Raises `conformal_route_refusal`'s words otherwise."""
    var refusal = conformal_route_refusal(family, device, mode, vendor)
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
        route.entry = EntryRef(conformal_host_native_v1, entry_ref_word(m, v, CONFORMAL_NATIVE_COUNT))
    else:
        route.entry = EntryRef(conformal_native_v1, entry_ref_word(m, v, CONFORMAL_NATIVE_COUNT))
    plan.route = route
    plan.member = MemberRef(EntryRef(member_late_entry(MEMBER_FAMILY_CONFORMAL, String("Conformal")), 0), 0)
    return plan^
