# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE EXPLAIN FAMILY IN CORE (lane misc-a, 2026-12-07; family 56, the TREEX group of
docs/plans/C_LIBRARY_PASS3_SPEC.md 1.6): its kind 3, ImportedTreeModel (xtrees/import_member.mojo), on the library's
own column, with NO Python. The row: `route.entry` the column's x_trees glue entry (xtrees/glue_runs.mojo
`x_trees_glue_v1`, the image every C route that reaches x_trees names: core/member_route_resolve.mojo's forest and
DART rows), the image the model is loaded into and predicted on. A GPU column compiles the same entry name (its own
image). The explainers (kinds 0 .. 2, lane misc-a2) are routed by `explain_route_kind` to the late-bound member
core/explain_member.mojo on the same glue entry.

The wiring lane's dispatch in core/member_route_resolve.mojo `member_route` (misc-a2-RESULT.md WIRING W-ROUTE-3
replaces W-ROUTE-1's call):

    if explain_route_serves(family):
        return _with_kind(explain_route_kind(family, kind, device, mode, vendor), kind)

THE GPU COLUMN (lane gpu-gaps, 2026-12-08): the glue image chooses every device body at build time by
`XTREES_DEVICE_OPS = TARGET_COLUMN != COLUMN_CPU` (xtrees/glue_runs.mojo:124): TreeSHAP values and interactions on
the retained device cache (tree_shap_cache_values_run / _interactions_run; an imported forest's
import_shap_values_run / _interactions_run), close its device release, the agnostic explainers' KernelSHAP and
permutation synthesis and solve on the device (kshap_synth_run, kshap_solve_run, pshap_synth_run, pshap_values_run;
the explained model predicts on its own state's column route), ImportedTreeModel.predict the device forest walk
(import_predict_run). tools/ops/api_coverage_declared.tsv names each guard line (route_gpu).

COST (AGENTS.md "Care"): resolution is a metadata operation, once per member construction; serial by nature."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_EXPLAIN
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the x_trees glue entry through its seam (lane w981: xtrees/seam_trees_glue.mojo; inlined in the single library; in a
# split build this row's own unit, capi/split/unit_explain.mojo, holds the glue and answers the seam: one acquire
# load per route after the first)
from xtrees.seam_trees_glue import seam_trees_glue
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.import_member import import_member_v2
from core.member_late_entry import member_late_entry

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
    """The plan of an Explain member on this library's column, kind not named (ImportedTreeModel's member). Once per
    state, at its construction."""
    return explain_route_kind(family, -1, device, mode, vendor)


def explain_route_kind(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an Explain member of `kind` (lane misc-a2): the explainers (kinds 0 .. 2) the LATE-BOUND member
    core/explain_member.mojo `explain_member_v1` (it calls the model's member through the state table, which reaches
    the host door: the construction path publishes it, core/member_late_entry.mojo, misc-a2-RESULT.md WIRING
    W-LATE-1), ImportedTreeModel (kind 3, or no kind named) its own member. Both on the column's x_trees glue entry.
    `plan.kind` is set by the resolver (`_with_kind`). Once per state, at its construction; one compare."""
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
    route.entry = EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT))
    if kind >= 0 and kind <= 2:
        plan.member = MemberRef(EntryRef(member_late_entry(MEMBER_FAMILY_EXPLAIN, String("Explain")), 0), 0)
    else:
        plan.member = MemberRef(EntryRef(import_member_v2, 0), 0)
    plan.route = route
    return plan^
