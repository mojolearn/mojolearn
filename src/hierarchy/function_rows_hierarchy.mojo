# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of the hierarchy functions (lane w530-t9, 2026-12-20; core/function_route.mojo THE ROUTE
ROWS), answered by the density unit (capi/split/unit_density.mojo, since lane w981), which holds the agglomerative body:

  mojolearn.hierarchy.functions.v1  hierarchy/linkage_fn_entry.mojo `hierarchy_fn_entry_v1` (cluster.hierarchy's
                                    linkage, fcluster, cophenet, leaves_list, inconsistent) on this column's ops. No
                                    companion (the entry chooses its column's ops at compile time)
  mojolearn.hierarchy.trees.v1      hierarchy/tree_fn_entry.mojo `hierarchy_tree_fn_entry_v1` (lane w804: the rest of
                                    cluster.hierarchy), in the same way

No state (a plan holds the row it returns). Once per function per process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from hierarchy.linkage_fn_entry import hierarchy_fn_entry_v1, HIERARCHY_FN_ABI, HIERARCHY_FN_OPERATION_COUNT
from hierarchy.tree_fn_entry import hierarchy_tree_fn_entry_v1, TREE_FN_ABI, TREE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_HIERARCHY_ROUTE_TABLES = "mojolearn.hierarchy.functions.v1, mojolearn.hierarchy.trees.v1"


def fn_hierarchy_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == HIERARCHY_FN_ABI or table == TREE_FN_ABI


def fn_hierarchy_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == HIERARCHY_FN_ABI:
        return FunctionRoute(EntryRef(hierarchy_fn_entry_v1, entry_ref_word(m, v, HIERARCHY_FN_OPERATION_COUNT)))
    if table == TREE_FN_ABI:
        return FunctionRoute(EntryRef(hierarchy_tree_fn_entry_v1, entry_ref_word(m, v, TREE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no hierarchy function row for table '" + table + "'")
