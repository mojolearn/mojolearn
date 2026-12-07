# SPDX-License-Identifier: Apache-2.0
"""THE ROUTE OF THE EXPLAIN FAMILY IN CORE (lane misc-a, 2026-12-07; family 56, the TREEX group of
docs/plans/C_LIBRARY_PASS3_SPEC.md 1.6): its kind 3, ImportedTreeModel (xtrees/import_member.mojo), on the library's
own column, with NO Python. The row: `route.entry` the column's x_trees glue entry (xtrees/glue_runs.mojo
`x_trees_glue_v1`, the image every C route that reaches x_trees names: core/member_route_resolve.mojo's forest and
DART rows), the image the model is loaded into and predicted on. A GPU column compiles the same entry name (its own
image). The explainers (kinds 0 .. 2) are not routed here yet (misc-a-RESULT.md: their nested-model admission is
owed), so a construction of one is refused by the member's kind check.

The wiring lane adds the import and two dispatch lines to core/member_route_resolve.mojo `member_route`
(misc-a-RESULT.md WIRING W-ROUTE-1):

    if explain_route_serves(family):
        return explain_route(family, device, mode, vendor)

and "Explain (56)" to its MEMBER_ROUTE_FAMILIES literal.

COST (AGENTS.md "Care"): resolution is a metadata operation, once per member construction; serial by nature."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_EXPLAIN
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from xtrees.glue_runs import x_trees_glue_v1
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.import_member import import_member_v2

#: The families this file routes, for the resolver's refusal words.
comptime EXPLAIN_ROUTE_FAMILIES = "Explain"


def explain_route_serves(family: Int) -> Bool:
    """Whether `explain_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_EXPLAIN


def _explain_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule (core/member_route_rule.mojo), in `member_route_refusal`'s order; "" when routed."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not explain_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + EXPLAIN_ROUTE_FAMILIES)
    return String("")


def explain_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an Explain member on this library's column. Once per state, at its construction."""
    var refusal = _explain_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.entry = EntryRef(x_trees_glue_v1, entry_ref_word(m, v, XT_OP_COUNT))
    plan.member = MemberRef(EntryRef(import_member_v2, 0), 0)
    plan.route = route
    return plan^
