# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREE FAMILIES' MEMBER ROUTES IN CORE (lane fam2-c, family wave pass 2, 2026-12-06): Tree 13, ExtraTrees 15,
Dart 17, IsolationForest 18 on this library's column (host or one GPU vendor) and numeric mode, with NO
Python and NO image loaded by Python. Forest 14 stays core/member_route_resolve.mojo's own row; Gbdt 16 moved to
core/member_route_rows_p3gbdt.mojo with lane M-GBDT (both columns; wired by W1C-CAPI). Two entry points
with exactly the signature and meaning of core/member_route_resolve.mojo `member_route` (the orchestrator wires them
into it):

  fam2c_route_serves(family) -> Bool                     the four families above
  fam2c_route(family, device, mode, vendor) -> MemberPlan  the plan, or the request rule's refusal in words

ONE LIBRARY PER COLUMN AND MODE (core/member_route_rule.mojo): the kernel entries of the library's own column are
compiled in and named here at compile time; a GPU column's names only under `comptime if not
MEMBER_ROUTE_COLUMN_HOST` (a host build would elaborate the device kernels; the pattern of member_route_resolve.mojo).
Every entry is named DIRECTLY, never resolved from a table a Python image publishes, and nothing here publishes
(the entry and member tables refuse a second publisher: the C library beside a Python image must never publish).

  family       CPU column (-D MOJOLEARN_COLUMN_CPU)                     GPU column (metal / cuda / hip, one mode)
  TREE 13      rf_host_forest_entry_native                             rf_gpu_forest_entry_native
               (ensemble/mojolearn_rf_host_run.mojo:860)                (ensemble/mojolearn_rf_gpu_run.mojo:654)
               member tree_member_v2 (xtrees/tree_member.mojo:24): the RandomForest image's forest entry, as the
               Python door routes it (bindings/forest_member_common_boundary_door.mojo:137, `rf_native_key`);
               `second` the ExtraTrees image's forest entry (lane M-TREES: a splitter='random' tree's fit and
               predicts, `tree_route_row`)
  EXTRA_TREES  et_host_forest_entry_native                             et_gpu_forest_entry_native
   15          (extratrees/mojolearn_et_host_run.mojo:432)              (extratrees/mojolearn_et_gpu_run.mojo:267, moved
                                                                        from bindings/_mojolearn_trees.mojo)
               member extra_trees_member_v2 (extratrees/extra_trees_member.mojo:23); the ExtraTrees image's entry
               (`trees_native_key`, the same door line)
               both rows: core/member_route_rows.mojo `forest_route_row` (entry, mode, vendor), the forest member
               RUN's slots (core/forest_member_run.mojo), word for word the Python door's (`forest_member_route`)
  (GBDT 16: core/member_route_rows_p3gbdt.mojo, lane M-GBDT; the GBDT GPU guard of lane afam2-c went with it: that
  file names the GPU row)
  DART 17      entry x_trees_dart_host_v1 (xtrees/dart_runs_host.mojo:74)       x_trees_dart_device_v1
                                                                                (xtrees/dart_runs_device.mojo:97)
               second x_trees_glue_v1 (xtrees/glue_runs.mojo:2116; the column's own compile of it)
               third the RandomForest image's forest entry the members fit in: rf_host_forest_entry_native /
               rf_gpu_forest_entry_native
               member dart_member_v2 (gbdt/dart_member.mojo:1217) (`dart_route_row`: gbdt/dart_member.mojo "Route
               slots"; the Python door's bindings/member_dart_boundary_door.mojo:109-122 + :158-159; the precedent
               checks/native_tests/bm_rest_boost_fits.mojo:276-288)
  ISOLATION    iforest_host_entry_native                               svm_iforest_entry_v1
  _FOREST 18   (isolation_forest/iforest_host_native_entry.mojo:247)    (isolation_forest/iforest_gpu_native_entry.mojo
                                                                        :251, moved from bindings/_mojolearn_iforest.mojo)
               member isolation_forest_member_v2 (isolation_forest/isolation_forest_member.mojo:1036)
               (`iforest_route_row`: entry, mode, vendor; the Python door's
               bindings/member_isolation_forest_boundary_door.mojo:96-99)

Each entry's layout word is the one its table's resolver builds (core/entry_table.mojo `entry_ref_word(mode, vendor,
<the table's operation count>)`: XF_OP_COUNT, XG_OP_COUNT, XD_OP_COUNT, XT_OP_COUNT, IF_OP_COUNT), so a member that
compares or keys on the word sees what the Python door hands it.

`fast`: every one of these families has a fast tier (docs/plans/FAST_PASS_TREES_2026-12-02.tsv rows GradientBoosting,
DART, RandomForest / DecisionTree, ExtraTrees, IsolationForest; bindings/merged_groups.json `_mojolearn_native_trees`
in both tiers): a fast library compiles these same entries in fast mode, so its routes name its fast kernels with
mode word 0; an identical library answers `fast` with its identical kernels (core/member_route_rule.mojo, the one
mode rule). No vendor refusal: every family has a kernel on Metal, CUDA and HIP (the `_mojolearn_native_trees` group
builds on every GPU target; bindings/macos/smoke.py exercises the iforest image on Metal).

ROUTE WORDS (spec C20): none of the four schema files declares route words. The image's bin count of a DecisionTree
n_bins=None and of the DART members (`bins_image`) is read by the member from its forest entry (XF_DT_DEFAULT_BINS),
not packed; the forests' fit tier (word 8) is the schema's mode word, written from the library's mode.

THE DEVICE PLAN of IsolationForest: the Python GPU door hands a multi-device plan (`owner.plan.devices`, read from
MOJOLEARN_IFOREST_DEVICE_COUNT, bindings/member_isolation_forest_boundary_door.mojo:105-113); `member_route` leaves
`plan.devices` to the caller (empty: the route's one device), as for every family.

Cost: a metadata operation with no independent numerical work to split (a handful of word writes, no call, no
lookup, no allocation but the plan's own); resolved once per member construction (C) and per public call where the
C library re-plans (capi `_plan`), never per row. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_DART,
    MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILIES_LIMIT,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import forest_route_row, member_route_row_device
# DecisionTree* and the DART members: the RandomForest images' forest entries
from ensemble.forest_fit_request import XF_OP_COUNT
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from ensemble.mojolearn_rf_gpu_run import rf_gpu_forest_entry_native
from xtrees.tree_member import tree_member_v2
# ExtraTrees*
from extratrees.extra_trees_member import extra_trees_member_v2
from extratrees.mojolearn_et_host_run import et_host_forest_entry_native
from extratrees.mojolearn_et_gpu_run import et_gpu_forest_entry_native
from ensemble.forest_store_publish import forest_store_publish_column
# DARTRegressor / DARTClassifier
from xtrees.dart_abi import XD_OP_COUNT
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.dart_runs_host import x_trees_dart_host_v1
from xtrees.dart_runs_device import x_trees_dart_device_v1
# the x_trees glue entry, handed out (lane w981, 2026-12-28: xtrees/seam_trees_glue.mojo, the seam the META rows use:
# inlined in the single library, so the same value as before; in a split build the address of the explain unit's
# compile of it, one acquire load per route after the first). The unit that holds these rows compiles no glue.
from xtrees.seam_trees_glue import seam_trees_glue
from gbdt.dart_member import dart_member_v2
# IsolationForest
from isolation_forest.iforest_entry import IF_OP_COUNT
from isolation_forest.isolation_forest_member import isolation_forest_member_v2
from isolation_forest.iforest_host_native_entry import iforest_host_entry_native
from isolation_forest.iforest_gpu_native_entry import svm_iforest_entry_v1

#: The families these rows route (on either column), for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime FAM2C_ROUTE_FAMILIES = "Tree (13), ExtraTrees (15), Dart (17), IsolationForest (18)"


def fam2c_route_serves(family: Int) -> Bool:
    """Whether these rows route `family` on this library's column: the four tree families, on either column."""
    return (family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_ISOLATION_FOREST)


@always_inline
def tree_route_row(mode: Int, vendor: Int, forest: EntryRef, extra_trees: EntryRef, glue: EntryRef) -> DeviceRoute:
    """The DecisionTree member route (lane M-TREES, pass 3): `forest_route_row` over the RandomForest image's forest
    entry (a splitter='best' tree, as before) with `second` the ExtraTrees image's forest entry, on which a
    splitter='random' tree (its NEW words the ET layout, core/tree_schema.mojo) fits and predicts, as the Python
    door's inner one-tree ExtraTrees estimator does on its own route (core/forest_member_run.mojo `_route_entry`),
    and `third` the x_trees glue entry of `forest_auxiliary_route`. A best-splitter state never reads `second`. Every
    entry is already compiled into this library (the TREE, EXTRA_TREES and DART rows): no new name."""
    var route = forest_auxiliary_route(mode, vendor, forest, glue)
    route.second = extra_trees
    route.has_second = True
    return route^


@always_inline
def forest_auxiliary_route(mode: Int, vendor: Int, forest: EntryRef, glue: EntryRef) -> DeviceRoute:
    """A forest member route (`forest_route_row`) with `third` the x_trees glue entry (xtrees/glue_runs.mojo
    `x_trees_glue_v1`, the column's own compile of it, as the DART row names it): the C path's `apply`,
    `staged_predict` and `predict_with_leaves` (core/forest_member_run.mojo `_auxiliary`: XT_FOREST_AUXILIARY, the
    body the Python door `forest_auxiliary` calls through the x_trees image). Lane M-TREES, pass 3; the Python doors'
    routes carry no third and never ask these queries."""
    var route = forest_route_row(mode, vendor, forest)
    route.third = glue
    route.has_third = True
    return route^


@always_inline
def dart_route_row(mode: Int, vendor: Int, dart: EntryRef, glue: EntryRef, forest: EntryRef) -> DeviceRoute:
    """The DART member route (gbdt/dart_member.mojo reads `entry` the x_trees DART entry, `second` its glue entry,
    `third` the RandomForest image's forest entry its members fit in, `mode`, `vendor`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = dart
    route.second = glue
    route.has_second = True
    route.third = forest
    route.has_third = True
    return route^


@always_inline
def iforest_route_row(mode: Int, vendor: Int, entry: EntryRef, glue: EntryRef) -> DeviceRoute:
    """The IsolationForest member route (isolation_forest/isolation_forest_member.mojo reads `entry`, `mode`,
    `vendor`, and `second`, the x_trees glue entry, by which a weighted fit's rows are drawn on the device)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    route.second = glue
    route.has_second = True
    return route^


def fam2c_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can: the resolver's own order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words. No state, no
    call; the success path builds nothing."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not fam2c_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the tree families these rows route (" + FAM2C_ROUTE_FAMILIES + ")")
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


def fam2c_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member (one of the four tree families) on this library's column: `plan.family`,
    `plan.member` (the family's member entry, capabilities 0) and `plan.route` (its kernel entries, the library's
    mode and vendor words, the family's row); params, devices, scope and pins are the caller's. Raises
    `fam2c_route_refusal`'s words otherwise. The route's mode is the library's (a `fast` an identical library
    answers runs the identical kernels)."""
    var refusal = fam2c_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_TREE:
            route = tree_route_row(m, v, EntryRef(rf_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                                   EntryRef(et_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                                   EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
        elif family == MEMBER_FAMILY_EXTRA_TREES:
            route = forest_auxiliary_route(m, v,
                EntryRef(et_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
        elif family == MEMBER_FAMILY_DART:
            route = dart_route_row(m, v,
                EntryRef(x_trees_dart_host_v1, entry_ref_word(m, v, XD_OP_COUNT)),
                EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)),
                EntryRef(rf_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)))
        else:
            route = iforest_route_row(m, v, EntryRef(iforest_host_entry_native, entry_ref_word(m, v, IF_OP_COUNT)),
                                      EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
    else:
        # the GPU forest entries' store transport tables (Tree, ExtraTrees and Dart name them), before any member of
        # this route asks for one (ensemble/forest_store_publish.mojo; lane w73-providers)
        if family != MEMBER_FAMILY_ISOLATION_FOREST:
            forest_store_publish_column()
        if family == MEMBER_FAMILY_TREE:
            route = tree_route_row(m, v, EntryRef(rf_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                                   EntryRef(et_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                                   EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
        elif family == MEMBER_FAMILY_EXTRA_TREES:
            route = forest_auxiliary_route(m, v,
                EntryRef(et_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
        elif family == MEMBER_FAMILY_DART:
            route = dart_route_row(m, v,
                EntryRef(x_trees_dart_device_v1, entry_ref_word(m, v, XD_OP_COUNT)),
                EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)),
                EntryRef(rf_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)))
        else:
            route = iforest_route_row(m, v, EntryRef(svm_iforest_entry_v1, entry_ref_word(m, v, IF_OP_COUNT)),
                                      EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
    if family == MEMBER_FAMILY_TREE:
        plan.member = MemberRef(EntryRef(tree_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_EXTRA_TREES:
        plan.member = MemberRef(EntryRef(extra_trees_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_DART:
        plan.member = MemberRef(EntryRef(dart_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(isolation_forest_member_v2, 0), 0)
    plan.route = route
    return plan^
