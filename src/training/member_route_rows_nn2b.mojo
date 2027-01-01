# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN_SCHEDULE AND NN_GENERATOR ROUTE ROWS (lane NN2b OPTIM-FN, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8,
14): the member families NN_SCHEDULE (67) and NN_GENERATOR (68) on this library's column and numeric mode, with NO
Python and NO table a Python image publishes. The signature and meaning of core/member_route_resolve.mojo
`member_route` (as core/member_route_rows_p3rand.mojo; the wiring lane adds the dispatch lines, nn2b-RESULT.md WIRING):

  nn2b_route_serves(family) -> Bool                       NN_SCHEDULE (67), NN_GENERATOR (68)
  nn2b_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  nn2b_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` the family's member entry
                                                          (training/schedule_member.mojo `schedule_member_v2`,
                                                          training/generator_member.mojo `generator_member_v2`)

The family numbers are docs/plans/C_LIBRARY_NN_SURFACE.md section 8's: core/member_families.mojo reserves 62 .. 72 and
the wiring lane names them there (MEMBER_FAMILY_NN_SCHEDULE 67, MEMBER_FAMILY_NN_GENERATOR 68); until it does, this
file states them (NN2B_FAMILY_*), and the wiring replaces these two lines by imports. Lane nn2b2: NN_OPTIM (66) is
routed here too (training/optim_member.mojo `optim_member_v2`: the member array block and the admit methods of
interface version 13 carry its steps).

The members read no slot of the route: the schedule member is host code with no kernel (every column the same), the
Generator names its column's primitive table at compile time (MEMBER_ROUTE_COLUMN_HOST). Both modes: an identical
library answers `fast` with its identical entries (core/member_route_rule.mojo).

Cost: a metadata operation, once per state's construction. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILIES_LIMIT, MEMBER_FAMILY_NN_SCHEDULE, MEMBER_FAMILY_NN_GENERATOR, MEMBER_FAMILY_NN_OPTIM,
)
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from training.schedule_member import schedule_member_v2
from training.generator_member import generator_member_v2
from training.optim_member import optim_member_v2

#: docs/plans/C_LIBRARY_NN_SURFACE.md section 8, now core/member_families.mojo's (lane wire-core)
comptime NN2B_FAMILY_NN_SCHEDULE = MEMBER_FAMILY_NN_SCHEDULE
comptime NN2B_FAMILY_NN_GENERATOR = MEMBER_FAMILY_NN_GENERATOR
#: lane nn2b2: the optimizers and ParamGroup (training/optim_member.mojo); their tables are the column's own, named
#: at compile time inside the member (MEMBER_ROUTE_COLUMN_HOST), so the plan carries no slot
comptime NN2B_FAMILY_NN_OPTIM = MEMBER_FAMILY_NN_OPTIM

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime NN2B_ROUTE_FAMILIES = "NN_OPTIM (66), NN_SCHEDULE (67), NN_GENERATOR (68)"


def nn2b_route_serves(family: Int) -> Bool:
    """Whether `nn2b_route` routes `family` (on either column)."""
    return (family == NN2B_FAMILY_NN_SCHEDULE or family == NN2B_FAMILY_NN_GENERATOR
            or family == NN2B_FAMILY_NN_OPTIM)


def nn2b_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not nn2b_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + NN2B_ROUTE_FAMILIES + ")")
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


def nn2b_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an NN_SCHEDULE or NN_GENERATOR member on this library's column. Raises `nn2b_route_refusal`'s
    words otherwise."""
    var refusal = nn2b_route_refusal(family, device, mode, vendor)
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
    if family == NN2B_FAMILY_NN_SCHEDULE:
        plan.member = MemberRef(EntryRef(schedule_member_v2, 0), 0)
    elif family == NN2B_FAMILY_NN_OPTIM:
        plan.member = MemberRef(EntryRef(optim_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(generator_member_v2, 0), 0)
    return plan^
