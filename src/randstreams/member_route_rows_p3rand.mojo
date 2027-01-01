# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COPULA AND RANDSTREAM ROUTE ROWS (lane N-RAND, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1,
7.0, 7.1 row N-RAND): the member families COPULA (52) and RANDSTREAM (53) on this library's column (host or one GPU
vendor) and numeric mode, with NO Python and NO table a Python image publishes. The signature and meaning of
core/member_route_resolve.mojo `member_route` (fam2-common.md:58-63, as core/member_route_rows_split.mojo; the wiring
lane adds the dispatch lines, RESULT "WIRING LINES"):

  p3rand_route_serves(family) -> Bool                       COPULA (52), RANDSTREAM (53)
  p3rand_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  p3rand_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` the family's member entry
                                                            (mcrisk/copula_member.mojo `copula_member_v2`,
                                                            randstreams/stream_member.mojo `randstream_member_v2`),
                                                            `plan.route` the library's mode and vendor words

The members read no slot of the route: each names its column's bodies at compile time (the CPU column's
`mcrisk_host_v1` / `rs_run_host`, a GPU column's `mcrisk_device_v1` / `rs_run_device`: the entries the Python doors
reach on the same column). Both columns, both modes: mcrisk and randstreams compile in every tier
(bindings/merged_groups.json: _mojolearn_mcrisk / _mojolearn_x_randstreams and their hosts), and an identical library
answers `fast` with its identical entries (the one mode rule of core/member_route_rule.mojo).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_COPULA, MEMBER_FAMILY_RANDSTREAM, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from mcrisk.copula_member import copula_member_v2
from randstreams.stream_member import randstream_member_v2

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime P3RAND_ROUTE_FAMILIES = "Copula (52), RandStream (53)"


def p3rand_route_serves(family: Int) -> Bool:
    """Whether `p3rand_route` routes `family` (on either column): COPULA and RANDSTREAM."""
    return family == MEMBER_FAMILY_COPULA or family == MEMBER_FAMILY_RANDSTREAM


def p3rand_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not p3rand_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + P3RAND_ROUTE_FAMILIES + ")")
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


def p3rand_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a COPULA or RANDSTREAM member on this library's column: `plan.family`, `plan.member` (the
    family's entry, capabilities 0: the caller asks), `plan.route` (the library's mode and vendor). Raises
    `p3rand_route_refusal`'s words otherwise."""
    var refusal = p3rand_route_refusal(family, device, mode, vendor)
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
    if family == MEMBER_FAMILY_COPULA:
        plan.member = MemberRef(EntryRef(copula_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(randstream_member_v2, 0), 0)
    return plan^
