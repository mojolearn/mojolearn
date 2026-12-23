# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of the cluster unit (lane w520-s3a, 2026-12-20; core/function_route.mojo THE ROUTE ROWS):

  mojolearn.cluster.functions.v1  x_cluster/cluster_fn_entry.mojo `cluster_fn_entry_v1` (kmeans_plusplus,
                                  estimate_bandwidth, get_bin_seeds, cluster_optics_dbscan, cluster_optics_xi): the
                                  clustering fits' own steps on this column's variants backend. No companion (the
                                  entry chooses its column's backend at compile time)
  mojolearn.vq.functions.v1       x_cluster/vq_fn_entry.mojo `vq_fn_entry_v1` (cluster.vq's whiten, vq, kmeans,
                                  kmeans2; lane w780) on this column's ops

No state (a plan holds the row it returns). Once per function per process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_cluster.cluster_fn_entry import cluster_fn_entry_v1, CLUSTER_FN_ABI, CLUSTER_FN_OPERATION_COUNT
from x_cluster.vq_fn_entry import vq_fn_entry_v1, VQ_FN_ABI, VQ_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CLUSTER_ROUTE_TABLES = "mojolearn.cluster.functions.v1, mojolearn.vq.functions.v1"


def fn_cluster_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == CLUSTER_FN_ABI or table == VQ_FN_ABI


def fn_cluster_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CLUSTER_FN_ABI:
        return FunctionRoute(EntryRef(cluster_fn_entry_v1, entry_ref_word(m, v, CLUSTER_FN_OPERATION_COUNT)))
    if table == VQ_FN_ABI:
        return FunctionRoute(EntryRef(vq_fn_entry_v1, entry_ref_word(m, v, VQ_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no cluster function row for table '" + table + "'")
