# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMN'S STORE ENTRIES OF THE META AND MODEL-SELECTION OPERATIONS (lane untangle2-meta, 2026-12-09: SPLIT out of
ensemble/member_route_rows_meta.mojo with its statements unchanged, but for `meta_route_glue`, which names the trees
glue through xtrees/seam_trees_glue.mojo). The META admission (Ensemble), the Split member, the cross-validation and
search function entries and the scorer calls all build `MetaRouteEntries` once per operation; they now name this
module, not the Ensemble rows (ensemble/member_route_rows_meta.mojo imports these names back, and its module note keeps
the table of what each entry is on each column).

  meta_route_glue()      the trees glue of this library's column and mode (xtrees/seam_trees_glue.mojo: the glue itself
                         in the single library, the trees unit's glue in a split build, asked once per process)
  meta_route_entries()   the prep stack's entries (x_prep/seam_prep.mojo), the msel helpers entry of this column, the
                         flags the Python door reads from the same column's images

Cost unchanged: resolved once per META construction or model-selection public operation, never per call or per row; in
a split build each seam is one acquire load after its first ask. No state of its own."""
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
# the trees glue (both columns: the column's own compile), handed out by the trees family's seam
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.seam_trees_glue import seam_trees_glue
# the metric program runner
from core.arena_prog_run import MetricRoute
# the cluster label-pair entry
from metrics.metrics_cluster_table import CLUSTER_OPERATION_COUNT
# the x_prep transport (the RFE rounds' programs)
from x_prep.prep_classify_prog_run import ClsRunPlan
from core.transport_abi import XP_OP_COUNT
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


@always_inline
def meta_route_glue() raises -> EntryRef:
    """The trees glue entry of this library's column and mode (the entry the Python admission resolves from the
    x_trees image's table with `xt_ref(TreesEntryKey(mode, vendor))`: the same function and the same layout word)."""
    return EntryRef(seam_trees_glue(), entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, XT_OP_COUNT))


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
