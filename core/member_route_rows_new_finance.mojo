# SPDX-License-Identifier: Apache-2.0
"""THE ROUTE OF THE COVARIANCE FAMILY IN CORE (lane new-finance, 2026-12-06): EmpiricalCovariance, ShrunkCovariance,
LedoitWolf and OAS (core/covariance_member.mojo) on the library's own column, with NO Python. The wiring lane adds
the two dispatch lines to core/member_route_resolve.mojo `member_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/new-finance-RESULT.md):

    if finance_route_serves(family):
        return finance_route(family, device, mode, vendor)

and the family number MEMBER_FAMILY_COVARIANCE to core/member_families.mojo (a new number the wiring lane picks).

THE ROW: the Discriminant row (core/member_route_rows_fam2b.mojo:174-176, :194-196): the x_prep transport of the
column (x_prep_transport_host_v1 on the CPU column, x_prep_transport_device_v1 on a GPU column; XP_OP_COUNT) and the
image's route flags (core/naive_bayes_member.mojo `naive_bayes_route_image_flags`): the member runs x_prep programs
(covariance/run.mojo) exactly as the Discriminant members do. Every GPU vendor builds the x_prep image, so no column
refuses the family. A GPU column's names are compiled only in a GPU build (`comptime if not
MEMBER_ROUTE_COLUMN_HOST`).

COST (AGENTS.md "Care"): resolution is a metadata operation (a few word writes), once per member construction;
serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_COVARIANCE
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from core.naive_bayes_member import naive_bayes_route_image_flags
<<<<<<< HEAD
from covariance.covariance_member import covariance_member_v2
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
=======
from core.covariance_member import covariance_member_v2
# the transport (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import seam_xp_transport_host, seam_xp_transport_device
>>>>>>> origin/lane/split-build
from x_prep.transport_abi import XP_OP_COUNT

#: The families this file routes, for the resolver's refusal words.
comptime FINANCE_ROUTE_FAMILIES = "Covariance"


def finance_route_serves(family: Int) -> Bool:
    """Whether `finance_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_COVARIANCE


def _finance_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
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
    if not finance_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + FINANCE_ROUTE_FAMILIES)
    return String("")


def finance_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a Covariance member on this library's column: `plan.family`, `plan.member` (capabilities 0) and
    `plan.route` (the x_prep transport, the library's mode and vendor words, the image's route flags). Raises the
    request rule's words otherwise. Once per state, at its construction."""
    var refusal = _finance_refusal(family, device, mode, vendor)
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
        route.entry = EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT))
        route.flags = naive_bayes_route_image_flags[False]()
    else:
        route.entry = EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT))
        route.flags = naive_bayes_route_image_flags[True]()
    plan.member = MemberRef(EntryRef(covariance_member_v2, 0), 0)
    plan.route = route
    return plan^
