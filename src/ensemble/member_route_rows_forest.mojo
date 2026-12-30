# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RANDOMFOREST'S ROUTE ROW (Forest, 14): moved unchanged from core/member_route_resolve.mojo `_own_route` by lane
split-build, 2026-12-08, into a rows file of its own so the trees unit of the split C library holds it (the other three
of the resolver's own families are core/member_route_rows_own.mojo, in the classical unit). The resolver keeps the
refusal rule and calls `forest_route_row` where it built the plan.

The entries: the forest entry under the word entry_ref_word(mode, vendor, XF_OP_COUNT) that core/forest_calls.mojo
the forest calls read (ensemble/mojolearn_rf_host_run.mojo on the CPU column, ensemble/mojolearn_rf_gpu_run.mojo on a GPU
column) and `third` the x_trees glue (apply, staged_predict, predict_with_leaves; lane M-TREES). Like every rows file
this module never imports the resolver.
"""
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_FOREST
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from ensemble.forest_member import forest_member_v2
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from ensemble.mojolearn_rf_gpu_run import rf_gpu_forest_entry_native
from ensemble.forest_store_publish import forest_store_publish_column
from ensemble.forest_fit_request import XF_OP_COUNT
from xtrees.member_route_rows_fam2c import forest_auxiliary_route
# the x_trees glue entry, handed out (lane w981: xtrees/seam_trees_glue.mojo; inlined in the single library, the
# explain unit's compile of it in a split build, asked once per route)
from xtrees.seam_trees_glue import seam_trees_glue
from xtrees.glue_abi import XT_OP_COUNT

#: The family of this rows file (listed in core/member_route_resolve.mojo MEMBER_ROUTE_FAMILIES).
comptime FOREST_ROUTE_FAMILIES = "Forest (14)"


def forest_route_serves(family: Int) -> Bool:
    """RandomForest's family."""
    return family == MEMBER_FAMILY_FOREST


def forest_route_row(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """RandomForest's plan (the request already admitted by the resolver's refusal rule). Once per state."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # `third` the x_trees glue: RandomForest's apply / staged_predict / predict_with_leaves (lane M-TREES)
        plan.route = forest_auxiliary_route(m, v,
            EntryRef(rf_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
            EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
    else:
        # the GPU forest entry's store transport tables, before any member of this route asks for one
        # (ensemble/forest_store_publish.mojo; lane w73-providers)
        forest_store_publish_column()
        plan.route = forest_auxiliary_route(m, v,
            EntryRef(rf_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
            EntryRef(seam_trees_glue(), entry_ref_word(m, v, XT_OP_COUNT)))
    plan.member = MemberRef(EntryRef(forest_member_v2, 0), 0)
    return plan^
