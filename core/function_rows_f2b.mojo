# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane P3-F2b FN-SURVSC (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the typed
function entries of the survival functions (`mojolearn.survival.functions.v1`, survival/host_entry.mojo) and of the
scorecard and inference functions (`mojolearn.preprocessing.scorecard.functions.v1`, core/scorecard_fn_entry.mojo).

Each is ONE core entry for both columns; it runs its family's RUN on the column's entry, which the row names by
address (the companion slot): the survival RUN (survival/host_entry.mojo `survival_run_host_v1`, `run_host` on the
host cores; the GPU image's survival/native_entry.mojo `survival_native_v1`, `run_device`) and the scorecard table
(x_prep/host/scorecard_host.mojo `scorecard_ops_host_v1`; x_prep/scorecard_device.mojo `scorecard_ops_device_v1`).
The same RUN entries the Python doors reach on the same column (bindings/survival_unpack.mojo `surv_run`,
bindings/prep_scorecard_native_door.mojo `_scorecard_entry`): bits unchanged. A GPU build never elaborates the host
RUN and a CPU build never the device one (`comptime if MEMBER_ROUTE_COLUMN_HOST`). The wiring lane adds the two
dispatch lines to core/function_route.mojo `_rows_route` (p3-f2b-RESULT.md WIRING LINES). No state (a plan holds the
row it returns)."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from survival.host_entry import (
    survival_fn_entry_v1, survival_run_host_v1, SURV_FN_ABI, SURV_FN_OPERATION_COUNT, SURV_FN_RUN_SLOT,
)
from survival.native_entry import survival_native_v1
<<<<<<< HEAD
from survival.scorecard_fn_entry import scorecard_fn_entry_v1, SC_FN_ABI, SC_FN_OPERATION_COUNT, SC_FN_TABLE_SLOT
from x_prep.host.scorecard_host import scorecard_ops_host_v1
from x_prep.scorecard_device import scorecard_ops_device_v1
=======
from core.scorecard_fn_entry import scorecard_fn_entry_v1, SC_FN_ABI, SC_FN_OPERATION_COUNT, SC_FN_TABLE_SLOT
# the scorecard operations (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import seam_scorecard_ops_host, seam_scorecard_ops_device
>>>>>>> origin/lane/split-build

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F2B_ROUTE_TABLES = "mojolearn.survival.functions.v1, mojolearn.preprocessing.scorecard.functions.v1"


def fn_f2b_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == SURV_FN_ABI or table == SC_FN_ABI


def fn_f2b_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SURV_FN_ABI:
        var route = FunctionRoute(EntryRef(survival_fn_entry_v1, entry_ref_word(m, v, SURV_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(SURV_FN_RUN_SLOT, survival_run_host_v1)
        else:
            route.companion(SURV_FN_RUN_SLOT, survival_native_v1)
        return route^
    if table == SC_FN_ABI:
        var route = FunctionRoute(EntryRef(scorecard_fn_entry_v1, entry_ref_word(m, v, SC_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(SC_FN_TABLE_SLOT, seam_scorecard_ops_host())
        else:
            route.companion(SC_FN_TABLE_SLOT, seam_scorecard_ops_device())
        return route^
    raise Error("RuntimeError: mojolearn core: no survival or scorecard function row for table '" + table + "'")
