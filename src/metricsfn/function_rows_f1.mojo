# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F1 FN-METRICS (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the
metrics' typed function entry `mojolearn.metrics.functions.v1` (core/metrics_fn_entry.mojo: log_loss, roc_curve,
det_curve; the door sequences moved into core). Like every metrics table it is ONE core entry for both columns: it
runs its programs on the column's x_metrics PROGRAM ENTRY, which the row names by address (slot 7), and takes the
column's range switches in its flags word (int 4), as core/function_route.mojo `_metrics_row` gives the five
metrics tables (the same words the Python door packs on that column: bits unchanged). The wiring lane adds the two
dispatch lines to core/function_route.mojo `_rows_route` (p3-f1-RESULT.md WIRING LINES). No state (a plan holds the
row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from metrics.metrics_fn_entry import metrics_fn_entry_v1, METRICS_FN_ABI, METRICS_FN_OPERATION_COUNT
from metrics.metrics_fn_request import (
    METRICS_FN_FLAG_RANGES, METRICS_FN_FLAG_OUTPUT_RANGES, METRICS_FN_FLAG_STORE, FA_PROGRAM, FA_CLUSTER, FA_R2,
    FI_FLAGS,
)
# the column's metric program and (lane P3-F1B) the label metrics' two more tables of the column (the same entries
# core/member_route_rows_meta.mojo and core/member_route_rows_fam2a.mojo name for the search scorers and the regressors'
# score), through the prep stack's entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a
# split build)
from x_prep.seam_prep import (
    seam_metrics_program_host, seam_metrics_program_device, seam_metrics_cluster_host, seam_metrics_cluster_device,
    seam_metrics_r2_host, seam_metrics_r2_device,
)

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F1_ROUTE_TABLES = "mojolearn.metrics.functions.v1"

#: The program entry's address slot and the flags int of the entry's request (core/metrics_fn_request.mojo).
comptime _PROGRAM_SLOT = FA_PROGRAM
comptime _FLAGS_SLOT = FI_FLAGS
#: The column's range switches: the host image runs `x_metrics_run_out` only (OUTPUT_RANGES), a GPU image the
#: ranges, the output ranges and the resident store (core/function_route.mojo `_METRICS_COLUMN_FLAGS`).
comptime _COLUMN_FLAGS = (
    METRICS_FN_FLAG_OUTPUT_RANGES if MEMBER_ROUTE_COLUMN_HOST
    else METRICS_FN_FLAG_RANGES | METRICS_FN_FLAG_OUTPUT_RANGES | METRICS_FN_FLAG_STORE)


def fn_f1_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == METRICS_FN_ABI


def fn_f1_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.metrics.functions.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != METRICS_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no metrics function row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = FunctionRoute(EntryRef(metrics_fn_entry_v1, entry_ref_word(m, v, METRICS_FN_OPERATION_COUNT)))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.companion(_PROGRAM_SLOT, seam_metrics_program_host())
        route.companion(FA_CLUSTER, seam_metrics_cluster_host())
        route.companion(FA_R2, seam_metrics_r2_host())
    else:
        route.companion(_PROGRAM_SLOT, seam_metrics_program_device())
        route.companion(FA_CLUSTER, seam_metrics_cluster_device())
        route.companion(FA_R2, seam_metrics_r2_device())
    route.or_word(_FLAGS_SLOT, _COLUMN_FLAGS)
    return route^
