# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane NEW-BIOMED (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the entry
tables of the biomedical functions on this library's column.

  table                                  CPU column                         GPU column
  mojolearn.survival.timevarying.v1      survival_tv_host_v1                survival_tv_device_v1
                                         (survival/cox_tv_entry.mojo)       (survival/cox_tv_entry_device.mojo)
  mojolearn.survival.coxpath.v1          survival_path_host_v1              survival_path_device_v1
  mojolearn.ecg.v1                       ecg_host_v1                        ecg_device_v1

Every table has its entry on both columns (the schemas' `devices`; the Schoenfeld residuals and the
proportional-hazards test list the CPU column only, so the column rule refuses them on a GPU library before the
row). `fast`: a fast library compiles these entries in fast mode (the bodies read GLOBAL_NUMERIC_MODE through
checks/numerics.mojo and core/d64_words.mojo; no relaxation of their own is defined yet). The wiring lane adds the
import and the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/new-biomed-RESULT.md). No state (a plan holds the row it returns); once per
function per process.
"""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from survival.cox_tv_entry import survival_tv_host_v1, SURVIVAL_TV_ABI, SURVIVAL_TV_OPERATION_COUNT
from survival.cox_tv_entry_device import survival_tv_device_v1
from survival.cox_path_entry import survival_path_host_v1, SURVIVAL_PATH_ABI, SURVIVAL_PATH_OPERATION_COUNT
from survival.cox_path_entry_device import survival_path_device_v1
from ecg.ecg_entry import ecg_host_v1, ECG_ABI, ECG_OPERATION_COUNT
from ecg.ecg_entry_device import ecg_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_BIOMED_ROUTE_TABLES = "mojolearn.survival.timevarying.v1, mojolearn.survival.coxpath.v1, mojolearn.ecg.v1"


def fn_biomed_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == SURVIVAL_TV_ABI or table == SURVIVAL_PATH_ABI or table == ECG_ABI


def fn_biomed_route(table: String) raises -> FunctionRoute:
    """The row of one of this lane's tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SURVIVAL_TV_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(survival_tv_host_v1, entry_ref_word(m, v, SURVIVAL_TV_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(survival_tv_device_v1, entry_ref_word(m, v, SURVIVAL_TV_OPERATION_COUNT)))
    if table == SURVIVAL_PATH_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(survival_path_host_v1, entry_ref_word(m, v, SURVIVAL_PATH_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(survival_path_device_v1,
                                          entry_ref_word(m, v, SURVIVAL_PATH_OPERATION_COUNT)))
    if table == ECG_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(ecg_host_v1, entry_ref_word(m, v, ECG_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(ecg_device_v1, entry_ref_word(m, v, ECG_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no biomed row for table '" + table + "'")
