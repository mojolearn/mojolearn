# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F7 FN-GRAPH (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the two typed
function entries of the graph, ANN and manifold functions.

  mojolearn.graph.functions.v1     core/graph_fn_entry.mojo `graph_fn_entry_v1` (connected_components ..
                                   neighbors_graph: 15 ops). ONE core entry for both columns: it runs the doors' RUN
                                   functions on the column's kernel entries, which the row names by address (the
                                   companions): the x_neighbors native entry (address 9), the ANN operations entry
                                   (10) and the UMAP operations entry (11), each the host file's on the CPU column and
                                   the device file's on a GPU column (the entries core/member_route_rows_fam2d.mojo
                                   and core/member_route_rows_fam2e.mojo route the same families to: the Python
                                   door's binding on that column runs the same functions, so the bits are the door's)
  mojolearn.manifold.functions.v1  spectral/fn_entry.mojo `manifold_fn_entry_v1` (spectral_embedding,
                                   diffusion_pseudotime). No companion: spectral_embedding makes its member on the column
                                   itself (core/member_route_resolve.mojo `member_route`), diffusion_pseudotime runs the
                                   fitted map's own query on the map's route (audit-p3-f7)

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (p3-f7-RESULT.md WIRING LINES).
No state (a plan holds the row it returns). Once per function per process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_neighbors.graph_fn_entry import (
    graph_fn_entry_v1, GRAPH_FN_ABI, GRAPH_FN_OPERATION_COUNT, GRAPH_FN_XN, GRAPH_FN_ANN, GRAPH_FN_UMAP,
)
from spectral.fn_entry import manifold_fn_entry_v1, MANIFOLD_FN_ABI, MANIFOLD_FN_OPERATION_COUNT
# lane w520-s3a (2026-12-20): scikit-learn's function forms of the cluster, decomposition and manifold classes
# (k_means, dbscan, ..., smacof), each its class made by name and fitted once (core/estimator_form.mojo). No companion:
# the class's own route is resolved at its construction by name, as the C library's mojolearn_estimator_new does
from decomposition.forms_entry import estimator_forms_entry_v1, FORMS_ABI, FORMS_OPERATION_COUNT
# the x_neighbors and ANN entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a
# split build)
from neighbors.seam_entries import nbr_xn_host_entry, nbr_xn_device_entry, nbr_ann_host_entry, nbr_ann_device_entry
from umap.ops_entry_host import umap_ops_host_v1
from umap.ops_entry_device import umap_ops_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F7_ROUTE_TABLES = "mojolearn.graph.functions.v1, mojolearn.manifold.functions.v1, mojolearn.estimator_forms.v1"


def fn_f7_route_serves(table: String) -> Bool:
    """Three compares per table; no state."""
    return table == GRAPH_FN_ABI or table == MANIFOLD_FN_ABI or table == FORMS_ABI


def fn_f7_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == GRAPH_FN_ABI:
        var route = FunctionRoute(EntryRef(graph_fn_entry_v1, entry_ref_word(m, v, GRAPH_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(GRAPH_FN_XN, nbr_xn_host_entry())
            route.companion(GRAPH_FN_ANN, nbr_ann_host_entry())
            route.companion(GRAPH_FN_UMAP, umap_ops_host_v1)
        else:
            route.companion(GRAPH_FN_XN, nbr_xn_device_entry())
            route.companion(GRAPH_FN_ANN, nbr_ann_device_entry())
            route.companion(GRAPH_FN_UMAP, umap_ops_device_v1)
        return route^
    if table == MANIFOLD_FN_ABI:
        # no companion (audit-p3-f7): spectral_embedding makes its member on this column and diffusion_pseudotime runs
        # the map's own query on the map's route, so the spectral entry the lane lent at address 2 is read by nobody
        return FunctionRoute(EntryRef(manifold_fn_entry_v1, entry_ref_word(m, v, MANIFOLD_FN_OPERATION_COUNT)))
    if table == FORMS_ABI:
        return FunctionRoute(EntryRef(estimator_forms_entry_v1, entry_ref_word(m, v, FORMS_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no graph / manifold function row for table '" + table + "'")
