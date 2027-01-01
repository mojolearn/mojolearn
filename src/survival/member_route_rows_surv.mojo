# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVIVAL AND SURVX ROUTE ROWS (lane N-SURV, pass 3 wave 1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1,
7.0, 7.1 row N-SURV): the member families SURVIVAL (44) and SURVX (45) on this library's column (host or one GPU
vendor) and numeric mode, with NO Python and NO table a Python image publishes. The signature and meaning of
core/member_route_resolve.mojo `member_route` (fam2-common.md:58-63, as core/member_route_rows_meta.mojo; the wiring
lane adds the dispatch lines: RESULT "WIRING LINES"):

  surv_route_serves(family) -> Bool                        SURVIVAL (44), SURVX (45)
  surv_route_refusal(family, device, mode, vendor)         the request rule's refusal in words, or ""
  surv_route(family, device, mode, vendor) -> MemberPlan   the plan: `plan.member` the family's member entry
                                                           (survival/survival_member.mojo `survival_member_v2`,
                                                           survx/survx_member.mojo `survx_member_v2`), `plan.route`

THE SLOTS, named at compile time from the tables the Python doors run (bindings/survival_unpack.mojo `surv_run`,
bindings/survx_run_door.mojo `survx_image_run`, bindings/survx_rsf_door.mojo `_table`):
  family     CPU column                                         GPU column (one vendor, one mode)
  SURVIVAL   none: the member runs survival/run.mojo `run_host`  entry  survival_native_v1 (survival/native_entry.mojo)
  SURVX      third  the forest's host table (ensemble/           entry  survx_native_v1 (survx/native_entry.mojo)
                    rsf_host_native.mojo `rsf_native_v1`); the   second survival_native_v1 (the Cox steps)
                    member runs the survx host bodies itself     third  the forest's device table (ensemble/rsf_native.mojo)
                                                                 fourth ensemble/rsf_release_entry.mojo (the resident
                                                                        forest's release)
  (the three RSF tables through ensemble/seam_rsf.mojo: lane untangle2-meta, 2026-12-09)
Every family directory runs `identical` and `fast` from the same entries (the one mode rule of
core/member_route_rule.mojo: an identical library answers `fast` with its identical entries; a fast library compiles
the families' fast tiers, survival/native_entry.mojo and survx/native_entry.mojo name their GLOBAL_NUMERIC_MODE slot).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SURVIVAL, MEMBER_FAMILY_SURVX, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from survival.survival_member import survival_member_v2
from survx.survx_member import survx_member_v2
from survival.native_abi import SURVIVAL_NATIVE_COUNT
from survival.native_entry import survival_native_v1
from survx.native_abi import SURVX_NATIVE_COUNT
from survx.native_entry import survx_native_v1
from survx.rsf_words import RSF_OPERATIONS
# lane untangle2-meta (2026-12-09, O1): the RSF tables are the trees family's (ensemble/rsf_*.mojo, moved from survx/
# unchanged), named through ensemble/seam_rsf.mojo: the tables themselves in the single library, the trees unit's in a
# split build (asked once per process), once per Survx route
from ensemble.seam_rsf import seam_rsf_host_table, seam_rsf_device_table, seam_rsf_release

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime SURV_ROUTE_FAMILIES = "Survival (44), Survx (45)"


def surv_route_serves(family: Int) -> Bool:
    """Whether `surv_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_SURVIVAL or family == MEMBER_FAMILY_SURVX


def surv_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not surv_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + SURV_ROUTE_FAMILIES + ")")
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


def survival_route_row(mode: Int, vendor: Int) -> DeviceRoute:
    """SURVIVAL: on a GPU column `entry` the survival GPU image's typed table; on the CPU column no slot."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(survival_native_v1, entry_ref_word(mode, vendor, SURVIVAL_NATIVE_COUNT))
    return route^


def survx_route_row(mode: Int, vendor: Int) raises -> DeviceRoute:
    """SURVX (module note's slots; the RSF tables through ensemble/seam_rsf.mojo, lane untangle2-meta)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.third = EntryRef(seam_rsf_host_table(), entry_ref_word(mode, vendor, RSF_OPERATIONS))
        route.has_third = True
    else:
        route.entry = EntryRef(survx_native_v1, entry_ref_word(mode, vendor, SURVX_NATIVE_COUNT))
        route.second = EntryRef(survival_native_v1, entry_ref_word(mode, vendor, SURVIVAL_NATIVE_COUNT))
        route.third = EntryRef(seam_rsf_device_table(), entry_ref_word(mode, vendor, RSF_OPERATIONS))
        route.fourth = EntryRef(seam_rsf_release(), entry_ref_word(mode, vendor, 1))
        route.has_second = True
        route.has_third = True
        route.has_fourth = True
    return route^


def surv_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a SURVIVAL / SURVX member on this library's column: `plan.family`, `plan.member` (capabilities 0:
    the caller asks), `plan.route`. Raises `surv_route_refusal`'s words otherwise."""
    var refusal = surv_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    if family == MEMBER_FAMILY_SURVIVAL:
        plan.route = survival_route_row(m, v)
        plan.member = MemberRef(EntryRef(survival_member_v2, 0), 0)
    else:
        plan.route = survx_route_row(m, v)
        plan.member = MemberRef(EntryRef(survx_member_v2, 0), 0)
    return plan^
