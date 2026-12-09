# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane P3-F6a FN-CONFCAUSAL (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the
typed function entries of the conformal, causal and resample functions. Each is ONE core entry for both columns
(Python-free host code: the door's sequence) that runs its family's request on the column's RUN entry, which the row
names by address as its companion, as core/function_rows_f1.mojo names the x_metrics program entry:

  table                               entry                                      companion slot  CPU column / GPU column
  mojolearn.conformal.functions.v1    conformal/fn_entry.mojo conformal_fn_entry_v1   8      conformal/host_entry.mojo conformal_host_native_v1 /
                                                                                             conformal/native_entry.mojo conformal_native_v1
  mojolearn.causal.functions.v1       causal/fn_entry.mojo causal_fn_entry_v1         17     causal/host_entry.mojo causal_host_native_v1 /
                                                                                             causal/native_entry.mojo causal_native_v1
  mojolearn.resample.functions.v1     resample/fn_entry.mojo resample_fn_entry_v1     11     resample/host/resample_native.mojo resample_native_v1 /
                                                                                             resample/resample_native.mojo resample_native_v1

The companion on each column is the entry the Python door reaches on that column (the host bodies on the CPU column,
the GPU image's table on a GPU column), with the same request words: the same bits as the door on the same column.
The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (p3-f6a-RESULT.md WIRING
LINES). No state (a plan holds the row it returns)."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from conformal.fn_entry import conformal_fn_entry_v1, CONF_FN_ABI, CONF_FN_OPERATION_COUNT
from conformal.host_entry import conformal_host_native_v1
from conformal.native_entry import conformal_native_v1
from causal.fn_entry import causal_fn_entry_v1, CAUSAL_FN_ABI, CAUSAL_FN_OPERATION_COUNT
from causal.host_entry import causal_host_native_v1
from causal.native_entry import causal_native_v1
from resample.fn_entry import resample_fn_entry_v1, RS_FN_ABI, RS_FN_OPERATION_COUNT
from resample.host.resample_native import resample_native_v1 as resample_host_native_v1
from resample.resample_native import resample_native_v1 as resample_device_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F6A_ROUTE_TABLES = "mojolearn.conformal.functions.v1, mojolearn.causal.functions.v1, mojolearn.resample.functions.v1"

#: The companion slots of the three entries' requests (each entry file's module note).
comptime _CONFORMAL_RUN_SLOT = 8
comptime _CAUSAL_RUN_SLOT = 17
comptime _RESAMPLE_TABLE_SLOT = 11


def fn_f6a_route_serves(table: String) -> Bool:
    """Three compares at most; no state."""
    return table == CONF_FN_ABI or table == CAUSAL_FN_ABI or table == RS_FN_ABI


def fn_f6a_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CONF_FN_ABI:
        var route = FunctionRoute(EntryRef(conformal_fn_entry_v1, entry_ref_word(m, v, CONF_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_CONFORMAL_RUN_SLOT, conformal_host_native_v1)
        else:
            route.companion(_CONFORMAL_RUN_SLOT, conformal_native_v1)
        return route^
    if table == CAUSAL_FN_ABI:
        var route = FunctionRoute(EntryRef(causal_fn_entry_v1, entry_ref_word(m, v, CAUSAL_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_CAUSAL_RUN_SLOT, causal_host_native_v1)
        else:
            route.companion(_CAUSAL_RUN_SLOT, causal_native_v1)
        return route^
    if table == RS_FN_ABI:
        var route = FunctionRoute(EntryRef(resample_fn_entry_v1, entry_ref_word(m, v, RS_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_RESAMPLE_TABLE_SLOT, resample_host_native_v1)
        else:
            route.companion(_RESAMPLE_TABLE_SLOT, resample_device_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no F6a function row for table '" + table + "'")
