# SPDX-License-Identifier: Apache-2.0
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
                                   diffusion_pseudotime). Its companion (address 2) is the column's spectral native
                                   entry (`spectral_native_v1` over the host or the device kernels, as
                                   core/member_route_rows_fam2d.mojo's SPECTRAL row); spectral_embedding makes its
                                   member on the column itself (core/member_route_resolve.mojo `member_route`)

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (p3-f7-RESULT.md WIRING LINES).
No state (a plan holds the row it returns). Once per function per process (at its plan)."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.graph_fn_entry import (
    graph_fn_entry_v1, GRAPH_FN_ABI, GRAPH_FN_OPERATION_COUNT, GRAPH_FN_XN, GRAPH_FN_ANN, GRAPH_FN_UMAP,
)
from spectral.fn_entry import manifold_fn_entry_v1, MANIFOLD_FN_ABI, MANIFOLD_FN_OPERATION_COUNT
from x_neighbors.native_descriptor_host import xn_native_v1 as xn_native_host_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_device_v1
from x_ann.ops_entry_host import ann_ops_host_v1
from x_ann.ops_entry_device import ann_ops_device_v1
from umap.ops_entry_host import umap_ops_host_v1
from umap.ops_entry_device import umap_ops_device_v1
from spectral.spectral_native_provider import spectral_native_v1
from spectral.spectral_native_host import SpectralHostKernels
from spectral.spectral_native_device import SpectralDeviceKernels

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F7_ROUTE_TABLES = "mojolearn.graph.functions.v1, mojolearn.manifold.functions.v1"

#: The spectral entry's address slot of the manifold request (spectral/fn_entry.mojo THE REQUEST).
comptime _SPECTRAL_SLOT = 2


def fn_f7_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == GRAPH_FN_ABI or table == MANIFOLD_FN_ABI


def fn_f7_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == GRAPH_FN_ABI:
        var route = FunctionRoute(EntryRef(graph_fn_entry_v1, entry_ref_word(m, v, GRAPH_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(GRAPH_FN_XN, xn_native_host_v1)
            route.companion(GRAPH_FN_ANN, ann_ops_host_v1)
            route.companion(GRAPH_FN_UMAP, umap_ops_host_v1)
        else:
            route.companion(GRAPH_FN_XN, xn_native_device_v1)
            route.companion(GRAPH_FN_ANN, ann_ops_device_v1)
            route.companion(GRAPH_FN_UMAP, umap_ops_device_v1)
        return route^
    if table == MANIFOLD_FN_ABI:
        var route = FunctionRoute(EntryRef(manifold_fn_entry_v1, entry_ref_word(m, v, MANIFOLD_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_SPECTRAL_SLOT, spectral_native_v1[SpectralHostKernels])
        else:
            route.companion(_SPECTRAL_SLOT, spectral_native_v1[SpectralDeviceKernels])
        return route^
    raise Error("RuntimeError: mojolearn core: no graph / manifold function row for table '" + table + "'")
