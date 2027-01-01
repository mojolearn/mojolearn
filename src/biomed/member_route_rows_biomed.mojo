# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE BIOMED MEMBER FAMILY IN CORE (lane NEW-BIOMED, 2026-12-06): for (family, device, numeric mode,
vendor), the filled `MemberPlan` of a CoxTimeVaryingFitter or ComBat state on this library's column, or a refusal in
words (core/member_route_rule.mojo, the same three refusals in the same order as `member_route_refusal`). The
resolver core/member_route_resolve.mojo `member_route` calls `biomed_route` for a family `biomed_route_serves`
answers (the wiring lane's dispatch lines: WIRING LINES of ~/mojolearn-evidence/briefs-20261206/new-biomed-RESULT.md).

  family (kinds)        CPU column                         GPU column (one vendor, one mode)
  BIOMED                member biomed_member_v2, no slot:  member biomed_member_v2; `entry` the survival device
  (0 CoxTimeVaryingFitter, the host RUN and the host        entry survival_native_v1 (survival/native_entry.mojo: the
   1 ComBat)            bodies are called directly         shared Cox fit's device column, SURVIVAL_NATIVE_COUNT
                                                           operations); ComBat and the start-stop concordance run on
                                                           their own device files (their context slots)

One row for every kind: the kind decides nothing here (the member reads `route.entry` only for kind 0 on a GPU
column). `fast`: a fast library compiles the same entries in fast mode (the survival family reads
GLOBAL_NUMERIC_MODE; ComBat's bodies are the identical ones: no relaxation is defined for it yet), an identical
library answers `fast` with its identical kernels (core/member_route_rule.mojo). Every GPU column (Metal included)
compiles the survival device entry and these bodies (binary64 words: core/d64_words.mojo), so no column refuses
the family. Cost: resolution is a few word writes, once per state at its construction; nothing per call or row.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_BIOMED, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from biomed.biomed_member import biomed_member_v2
from survival.native_entry import survival_native_v1
from survival.native_abi import SURVIVAL_NATIVE_COUNT

#: The families these rows route, for a refusal's words (the wiring lane adds "Biomed (<n>)" to
#: core/member_route_resolve.mojo MEMBER_ROUTE_FAMILIES).
comptime BIOMED_ROUTE_FAMILIES = "Biomed"


def biomed_route_serves(family: Int) -> Bool:
    """Whether these rows route `family` (the BIOMED family, on both columns)."""
    return family == MEMBER_FAMILY_BIOMED


def biomed_route_row(mode: Int, vendor: Int) -> DeviceRoute:
    """The BIOMED route (biomed/biomed_member.mojo): on a GPU column `entry` the survival device entry; on the CPU
    column no slot."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(survival_native_v1, entry_ref_word(mode, vendor, SURVIVAL_NATIVE_COUNT))
    return route^


def biomed_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can: a family they do not route, then
    the device, vendor and mode rule in `member_route_refusal`'s order. No state, no call."""
    if not biomed_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in these rows; they route " + BIOMED_ROUTE_FAMILIES)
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


def biomed_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route`'s signature and meaning for the BIOMED family: `plan.family`, `plan.member` (the family's member
    entry, capabilities 0) and `plan.route`. Raises `biomed_route_refusal`'s words otherwise. Once per construction;
    word writes only."""
    var refusal = biomed_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    plan.route = biomed_route_row(m, v)
    plan.member = MemberRef(EntryRef(biomed_member_v2, 0), 0)
    return plan^
