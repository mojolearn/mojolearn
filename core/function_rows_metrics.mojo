# SPDX-License-Identifier: Apache-2.0
"""THE METRICS TABLES' FUNCTION ROUTE ROWS (the template of a route row; moved unchanged from core/function_route.mojo
by lane split-build, 2026-12-08, into a rows file of their own so a family unit of the split C library can hold them:
core/function_route_rows.mojo dispatches to `fn_metrics_route` first, as core/function_route.mojo did to its own rows).

Every metrics entry is ONE core entry for both columns (core/metrics_*_entry.mojo: Python-free, it builds and
runs its program on the x_metrics PROGRAM ENTRY the request names by address) and takes the column's range
switches in its flags word, as the Python door packs them (bindings/metrics_reg_door.mojo:297-303 from
bindings/arena_prog_native_door.mojo:695-709 `metric_route_of`): the host image has `x_metrics_run_out` only
(OUTPUT_RANGES), a GPU image `x_metrics_run_ranges` and `x_metrics_run_out` and the resident store
(MP_HAS_STORE: RANGES | OUTPUT_RANGES | STORE). The same words, so the same program runs as under the Python door
on the same column (bits: unchanged). The C path never sets an entry's ADMITTED bit: each entry runs the
refusals of an outside caller itself, in the door's words.
"""
from core.entry_table import EntryRef, entry_ref_word
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.function_call import FunctionRoute
from metrics.metrics_reg_entry import (
    metrics_reg_entry_v1, METRICS_REG_ABI, METRICS_REG_OPERATION_COUNT, METRICS_REG_FLAG_RANGES,
    METRICS_REG_FLAG_OUTPUT_RANGES, METRICS_REG_FLAG_STORE,
)
<<<<<<< HEAD
from metrics.metrics_cls_entry import metrics_cls_entry_v1, METRICS_CLS_ABI, METRICS_CLS_OPERATION_COUNT
from metrics.metrics_cluster_entry import metrics_cluster_entry_v1, METRICS_CLUSTER_ABI, METRICS_CLUSTER_OPERATION_COUNT
from metrics.metrics_curve_entry import metrics_curve_entry_v1, METRICS_CURVE_ABI, METRICS_CURVE_OPERATION_COUNT
from metrics.metrics_rank_entry import metrics_rank_entry_v1, METRICS_RANK_ABI, METRICS_RANK_OPERATION_COUNT
from x_metrics.descriptor_host import metrics_program_host_v1
from x_metrics.descriptor_device import metrics_program_device_v1
=======
from core.metrics_cls_entry import metrics_cls_entry_v1, METRICS_CLS_ABI, METRICS_CLS_OPERATION_COUNT
from core.metrics_cluster_entry import metrics_cluster_entry_v1, METRICS_CLUSTER_ABI, METRICS_CLUSTER_OPERATION_COUNT
from core.metrics_curve_entry import metrics_curve_entry_v1, METRICS_CURVE_ABI, METRICS_CURVE_OPERATION_COUNT
from core.metrics_rank_entry import metrics_rank_entry_v1, METRICS_RANK_ABI, METRICS_RANK_OPERATION_COUNT
# the column's metric program (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import seam_metrics_program_host, seam_metrics_program_device
>>>>>>> origin/lane/split-build

#: The metrics tables (the refusal's words name them with every rows file's; core/function_route.mojo's
#: FUNCTION_ROUTE_OWN_TABLES before the move).
comptime FN_METRICS_ROUTE_TABLES = "mojolearn.metrics.regression.v1, mojolearn.metrics.classification.v1, mojolearn.metrics.clustering.v1, mojolearn.metrics.curves.v1, mojolearn.metrics.ranking.v1"

#: The flags word of every metrics table on this column (the five tables share the bit values 4, 8, 16).
comptime _METRICS_COLUMN_FLAGS = (
    METRICS_REG_FLAG_OUTPUT_RANGES if MEMBER_ROUTE_COLUMN_HOST
    else METRICS_REG_FLAG_RANGES | METRICS_REG_FLAG_OUTPUT_RANGES | METRICS_REG_FLAG_STORE)


def fn_metrics_route_serves(table: String) -> Bool:
    """The metrics tables."""
    return (table == METRICS_REG_ABI or table == METRICS_CLS_ABI or table == METRICS_CLUSTER_ABI
            or table == METRICS_CURVE_ABI or table == METRICS_RANK_ABI)


def _metrics_row(entry: NativeDescriptorCall, operations: Int, program_slot: Int,
                 flags_slot: Int) raises -> FunctionRoute:
    """One metrics table's row: its entry, the column's program entry at address `program_slot`, the column's
    range flags OR-ed into int `flags_slot`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = FunctionRoute(EntryRef(entry, entry_ref_word(m, v, operations)))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.companion(program_slot, seam_metrics_program_host())
    else:
        route.companion(program_slot, seam_metrics_program_device())
    route.or_word(flags_slot, _METRICS_COLUMN_FLAGS)
    return route^


def fn_metrics_route(table: String) raises -> FunctionRoute:
    """The row of a metrics table (request layouts: core/metrics_reg_entry.mojo:24-37 program address 5, flags
    int 3; core/metrics_cls_entry.mojo:51-66 address 4, int 7; core/metrics_cluster_entry.mojo:18-30 address 3,
    int 5; core/metrics_curve_entry.mojo:27-49 address 5, int 5; core/metrics_rank_entry.mojo:20-34 address 4,
    int 5)."""
    if table == METRICS_REG_ABI:
        return _metrics_row(metrics_reg_entry_v1, METRICS_REG_OPERATION_COUNT, 5, 3)
    if table == METRICS_CLS_ABI:
        return _metrics_row(metrics_cls_entry_v1, METRICS_CLS_OPERATION_COUNT, 4, 7)
    if table == METRICS_CLUSTER_ABI:
        return _metrics_row(metrics_cluster_entry_v1, METRICS_CLUSTER_OPERATION_COUNT, 3, 5)
    if table == METRICS_CURVE_ABI:
        return _metrics_row(metrics_curve_entry_v1, METRICS_CURVE_OPERATION_COUNT, 5, 5)
    if table == METRICS_RANK_ABI:
        return _metrics_row(metrics_rank_entry_v1, METRICS_RANK_OPERATION_COUNT, 4, 5)
    raise Error("RuntimeError: mojolearn core: no metrics row for table '" + table + "'")
