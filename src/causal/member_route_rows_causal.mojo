# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL ROUTE ROW (lane causal, E3a META-CAUSAL, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 1.5 row CAUSAL,
5.1, 7.2 row E3a): the member family CAUSAL on this library's column (host or one GPU vendor) and numeric mode, with
NO Python and NO table a Python image publishes. The signature and meaning of core/member_route_resolve.mojo
`member_route` (fam2-common.md:58-63, as core/member_route_rows_surv.mojo; the wiring lane adds the dispatch lines:
the lane's RESULT "WIRING"):

  causal_route_serves(family) -> Bool                        CAUSAL
  causal_route_refusal(family, device, mode, vendor)         the request rule's refusal in words, or ""
  causal_route(family, device, mode, vendor) -> MemberPlan   `plan.member` causal/causal_member.mojo
                                                             `causal_member_v1`, `plan.route`

THE SLOT, named at compile time from the table the Python doors run (bindings/causal_unpack.mojo `causal_run`):
  CPU column  none: the member runs the host bodies itself (the doors' host column; causal/causal_member.mojo THE
              COLUMN, a compile-time test of MEMBER_ROUTE_COLUMN_HOST)
  GPU column  entry  causal_native_v1 (causal/native_entry.mojo: the causal GPU image's typed table, one operation)
The nuisance models' members (the linear family's LogisticRegression / LinearRegression / Ridge) are not this row's:
their plans are resolved by the admission (ensemble/meta_admit_causal.mojo, `member_route` of their own family) and
handed to the member (causal/causal_plans.mojo), so this file imports no resolver (an import cycle).
`identical` and `fast` run the same entry (causal/native_entry.mojo names its GLOBAL_NUMERIC_MODE slot; the one mode
rule of core/member_route_rule.mojo).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_CAUSAL, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from causal.causal_member import causal_member_v1
from causal.native_abi import CAUSAL_NATIVE_COUNT
from causal.native_entry import causal_native_v1

#: The families this row routes, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime CAUSAL_ROUTE_FAMILIES = "Causal"


def causal_route_serves(family: Int) -> Bool:
    """Whether `causal_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_CAUSAL


def causal_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this row cannot route, or "" when it can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not causal_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families this row routes (" + CAUSAL_ROUTE_FAMILIES + ")")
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


def causal_route_row(mode: Int, vendor: Int) -> DeviceRoute:
    """CAUSAL: on a GPU column `entry` the causal GPU image's typed table; on the CPU column no slot."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(causal_native_v1, entry_ref_word(mode, vendor, CAUSAL_NATIVE_COUNT))
    return route^


def causal_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a CAUSAL member on this library's column: `plan.family`, `plan.member` (capabilities 0: the
    caller asks), `plan.route`. Raises `causal_route_refusal`'s words otherwise."""
    var refusal = causal_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    plan.route = causal_route_row(m, v)
    plan.member = MemberRef(EntryRef(causal_member_v1, 0), 0)
    return plan^
