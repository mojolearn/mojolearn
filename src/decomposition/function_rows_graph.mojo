# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the graph functions (lane w981, 2026-12-28: moved out of
decomposition/function_rows_f7.mojo, the same statements, so that the graph functions are a library unit of their own,
capi/split/unit_graphfn.mojo; core/function_route.mojo THE ROUTE ROWS).

  mojolearn.graph.functions.v1     x_neighbors/graph_fn_entry.mojo `graph_fn_entry_v1` (connected_components ..
                                   neighbors_graph). ONE core entry for both columns: it runs the doors' RUN
                                   functions on the column's kernel entries, which the row names by address (the
                                   companions): the x_neighbors native entry (address 9), the ANN operations entry
                                   (10) and the UMAP operations entry (11), each the host file's on the CPU column and
                                   the device file's on a GPU column (the entries cluster/member_route_rows_fam2d.mojo
                                   and decomposition/member_route_rows_fam2e.mojo route the same families to, so the
                                   bits are those members')
  mojolearn.spatial.kdtree.v1      x_neighbors/kdtree_fn_entry.mojo `kdtree_fn_entry_v1` (scipy.spatial's tree
                                   functions; lane w1024: out of the table above, for a request of its own size). No
                                   companion: it routes the KDTree member itself, or asks the cluster unit's tree

The three companions are handed out: the x_neighbors and ANN entries by the nbr stack (neighbors/seam_entries.mojo),
the UMAP operations entry by the decomposition unit (decomposition/seam_umap_ops.mojo). In the single library each is
the entry itself, inlined; in a split build each is asked once per function of this table per process, so this row's
unit compiles neither the neighbor search nor UMAP. No state (a plan holds the row it returns). Once per function per
process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_neighbors.graph_fn_entry import (
    graph_fn_entry_v1, GRAPH_FN_ABI, GRAPH_FN_OPERATION_COUNT, GRAPH_FN_XN, GRAPH_FN_ANN, GRAPH_FN_UMAP,
)
# the x_neighbors and ANN entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a
# split build)
from neighbors.seam_entries import nbr_xn_host_entry, nbr_xn_device_entry, nbr_ann_host_entry, nbr_ann_device_entry
# the UMAP operations entry, handed out by the decomposition unit (inlined in the single library)
from decomposition.seam_umap_ops import decomp_umap_ops_host_entry, decomp_umap_ops_device_entry

# scipy.spatial's tree functions' table (lane w1024)
from x_neighbors.kdtree_fn_entry import kdtree_fn_entry_v1, KDTREE_FN_ABI, KDTREE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_GRAPH_ROUTE_TABLES = "mojolearn.graph.functions.v1, mojolearn.spatial.kdtree.v1"


def fn_graph_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == GRAPH_FN_ABI or table == KDTREE_FN_ABI


def fn_graph_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == GRAPH_FN_ABI:
        var route = FunctionRoute(EntryRef(graph_fn_entry_v1, entry_ref_word(m, v, GRAPH_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(GRAPH_FN_XN, nbr_xn_host_entry())
            route.companion(GRAPH_FN_ANN, nbr_ann_host_entry())
            route.companion(GRAPH_FN_UMAP, decomp_umap_ops_host_entry())
        else:
            route.companion(GRAPH_FN_XN, nbr_xn_device_entry())
            route.companion(GRAPH_FN_ANN, nbr_ann_device_entry())
            route.companion(GRAPH_FN_UMAP, decomp_umap_ops_device_entry())
        return route^
    if table == KDTREE_FN_ABI:
        return FunctionRoute(EntryRef(kdtree_fn_entry_v1, entry_ref_word(m, v, KDTREE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no graph function row for table '" + table + "'")
