# SPDX-License-Identifier: Apache-2.0
"""THE ENSEMBLE ROUTE ROW IN CORE (lane p3-e0 META-CORE, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.4):
the META member family ENSEMBLE (39) on this library's column (host or one GPU vendor) and numeric mode, with NO
Python and NO table a Python image publishes. Two entry points with exactly the signature and meaning of
core/member_route_resolve.mojo `member_route` (fam2-common.md:58-63; the wiring lane adds the two lines):

  meta_route_serves(family) -> Bool                      ENSEMBLE (39); SEARCH (40) and PIPELINE (41) are placeholders
                                                         with no member entry (core/member_families.mojo:73-74): not routed
  meta_route(family, device, mode, vendor) -> MemberPlan the plan, or the request rule's refusal in words

and the entries THE ADMISSION (core/meta_admit.mojo) writes into the META plan store, per column
(`meta_route_entries`), so no store field is read from a table a Python image publishes:

  store field (core/ensemble_member.mojo)    CPU column (-D MOJOLEARN_COLUMN_CPU)          GPU column (metal / cuda / hip)
  the trees glue (`_new`, the plan's          x_trees_glue_v1 (xtrees/glue_runs.mojo:2116)  the same entry, the column's own
    `route.second`)                           word entry_ref_word(m, v, XT_OP_COUNT)        compile of it (fam2c's DART row
                                                                                            names it on both columns)
  the metric route (`meta_plan_metric`,       metrics_program_host_v1                       metrics_program_device_v1
    a search's MselOtherTier.route)           (x_metrics/descriptor_host.mojo:15):          (x_metrics/descriptor_device.mojo:19):
                                              ranges False, output ranges True, store False ranges True, output ranges True,
                                                                                            store True
  the search labels' cluster entry            metrics_cluster_host_v1                       metrics_cluster_device_v1
    (`meta_plan_search_labels`)               (metrics/host/cluster_entry_host.mojo:189)    (metrics/cluster_entry_device.mojo:248)
                                              word CLUSTER_OPERATION_COUNT                  the same word
  the RFE rounds' program plan                x_prep_transport_host_v1                      x_prep_transport_device_v1
    (`meta_plan_rfe`, a ClsRunPlan)           (x_prep/transport_host.mojo:18): no out,      (x_prep/transport_device.mojo:67): out,
                                              scratch, ranges, store, take-rows             scratch, ranges, store, take-rows
  the splitters' route (`meta_plan_split`,    msel_helpers_host_v1                          msel_helpers_device_v1
    MselSplitSpec.route)                      (core/msel_helpers_host.mojo:294) + the       (core/msel_helpers_device.mojo:498) +
                                              metric program above                          the metric program above
  the nested plans                            `member_route(nested family, ...)`: a nested state of this library already
                                              carries it (core/meta_admit.mojo `meta_nested_of_state`)

THE FLAGS ARE THE PYTHON DOOR'S, FROM THE SAME SOURCE: the metric route's three switches are what
bindings/arena_prog_native_door.mojo:695-709 `metric_route_of` reads from the loaded image (`x_metrics_run_ranges`
exported only by the device image bindings/_mojolearn_x_metrics.mojo:104, `x_metrics_run_out` by both,
bindings/_mojolearn_x_metrics_host.mojo:85; the store bit is the device entry's MP_CAPABILITIES answer, the constant
MP_HAS_RANGES | MP_HAS_STORE of x_metrics/descriptor_device.mojo:33, the host entry answers 0 at :22); the x_prep
capabilities are what bindings/member_rfe_boundary_door.mojo:466-476 `rfe_image` reads (every one exported by the
device image only: the table of core/naive_bayes_member.mojo `naive_bayes_route_image_flags`). So a C admission
writes the store what the Python admission writes on the same column and mode: the same runs, the same bits.

ONE LIBRARY PER COLUMN AND MODE (core/member_route_rule.mojo): every entry is compiled in and named here at compile
time; a GPU column's names only under `comptime if not MEMBER_ROUTE_COLUMN_HOST`. Nothing here publishes (the entry
and member tables refuse a second publisher: the C library beside a Python image must never publish). `fast`: the
x_trees, x_metrics, metrics, x_prep and model-selection images all have a fast tier (bindings/merged_groups.json);
a fast library compiles these same entries in fast mode (mode word 0), an identical library answers `fast` with its
identical entries (the one mode rule). No vendor refusal: every entry builds on every GPU target.

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; resolved once per META
construction (C: `mojolearn_estimator_new_named`), never per call or per row. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_COUNT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from ensemble.ensemble_member import ensemble_member_v2
# the trees glue (both columns: the column's own compile)
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.glue_runs import x_trees_glue_v1
# the metric program runner
from core.arena_prog_run import MetricRoute
# the cluster label-pair entry
<<<<<<< HEAD
from metrics.metrics_cluster_table import CLUSTER_OPERATION_COUNT
from metrics.host.cluster_entry_host import metrics_cluster_host_v1
from metrics.cluster_entry_device import metrics_cluster_device_v1
=======
from core.metrics_cluster_table import CLUSTER_OPERATION_COUNT
>>>>>>> origin/lane/split-build
# the x_prep transport (the RFE rounds' programs)
from x_prep.prep_classify_prog_run import ClsRunPlan
from x_prep.transport_abi import XP_OP_COUNT
# the prep stack's entries: the metric program, the cluster entry, the transport (x_prep/seam_prep.mojo: inlined in the
# single library, the prep unit's in a split build)
from x_prep.seam_prep import (
    seam_metrics_program_host, seam_metrics_program_device, seam_metrics_cluster_host, seam_metrics_cluster_device,
    seam_xp_transport_host, seam_xp_transport_device,
)
# the model-selection helpers (the splitters' route)
from model_selection.msel_split_plan_run import MselSplitRoute
from model_selection.msel_entry_table import MH_OP_COUNT
from model_selection.msel_helpers_host import msel_helpers_host_v1
from model_selection.msel_helpers_device import msel_helpers_device_v1

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime META_ROUTE_FAMILIES = "Ensemble (39)"


def meta_route_serves(family: Int) -> Bool:
    """Whether `meta_route` routes `family` (on either column): the META family ENSEMBLE only."""
    return family == MEMBER_FAMILY_ENSEMBLE


def meta_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words. No state, no
    call; the success path builds nothing."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not meta_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the META families these rows route (" + META_ROUTE_FAMILIES + ")")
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


@always_inline
def meta_route_glue() -> EntryRef:
    """The trees glue entry of this library's column and mode (the entry the Python admission resolves from the
    x_trees image's table with `xt_ref(TreesEntryKey(mode, vendor))`: the same function and the same layout word)."""
    return EntryRef(x_trees_glue_v1, entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, XT_OP_COUNT))


def meta_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a META member (family ENSEMBLE) on this library's column: `plan.family`, `plan.member`
    (ensemble_member_v2, capabilities 0) and `plan.route` (the library's mode and vendor words; `second` the trees
    glue, which core/ensemble_member.mojo `_new` reads, `has_second` True). Params (the six META words: kind, plan
    store handle, flag, folds, worker bound, serving), devices, scope and pins are the caller's
    (core/meta_admit.mojo `meta_admit_plan`). Raises `meta_route_refusal`'s words otherwise. The route's mode is the
    library's (a `fast` an identical library answers runs the identical entries)."""
    var refusal = meta_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.second = meta_route_glue()
    route.has_second = True
    plan.route = route
    plan.member = MemberRef(EntryRef(ensemble_member_v2, 0), 0)
    return plan^


struct MetaRouteEntries(ImplicitlyCopyable, Movable):
    """The entries of this library's column that THE ADMISSION writes into the META plan store (module note), each
    typed as the store field that holds it. Built once per META construction (`meta_route_entries`)."""
    var glue: EntryRef
    var metric: MetricRoute
    var cluster: EntryRef
    var prep: ClsRunPlan
    var split: MselSplitRoute

    def __init__(out self, glue: EntryRef, metric: MetricRoute, cluster: EntryRef, prep: ClsRunPlan,
                 split: MselSplitRoute):
        self.glue = glue
        self.metric = metric
        self.cluster = cluster
        self.prep = prep
        self.split = split


def meta_route_entries() raises -> MetaRouteEntries:
    """This library's column's store entries (module note's table): the prep stack's entries (x_prep/seam_prep.mojo:
    the compile-time names in the single library; asked once each from the prep unit in a split build, once per
    call of this function, which is once per public operation), the flags the Python door reads from the same
    column's images. No table read."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var program = seam_metrics_program_host()
        var metric = MetricRoute(program, False, True, False)
        var split = MselSplitRoute(EntryRef(msel_helpers_host_v1, entry_ref_word(m, v, MH_OP_COUNT)),
                                   program, False, True)
        split.store = False
        return MetaRouteEntries(
            meta_route_glue(),
            metric,
            EntryRef(seam_metrics_cluster_host(), entry_ref_word(m, v, CLUSTER_OPERATION_COUNT)),
            ClsRunPlan(EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT)),
                       False, False, False, False, False),
            split)
    else:
        var program = seam_metrics_program_device()
        var metric = MetricRoute(program, True, True, True)
        var split = MselSplitRoute(EntryRef(msel_helpers_device_v1, entry_ref_word(m, v, MH_OP_COUNT)),
                                   program, True, True)
        split.store = True
        return MetaRouteEntries(
            meta_route_glue(),
            metric,
            EntryRef(seam_metrics_cluster_device(), entry_ref_word(m, v, CLUSTER_OPERATION_COUNT)),
            ClsRunPlan(EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT)),
                       True, True, True, True, True),
            split)
