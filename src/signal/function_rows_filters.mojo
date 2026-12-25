# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of scipy.signal's designs, responses and systems, out of signal/function_rows_new_signal.mojo
unchanged (lane w860, 2026-12-25: the split library's `filters` unit holds them; core/function_route.mojo THE ROUTE ROWS):

  mojolearn.signal.filters.v1  signal/filters_fn_entry.mojo (lane w752): filter designs and forms, host arithmetic on a
                               filter's own numbers, so the one entry serves every column
  mojolearn.signal.samples.v1  signal/samples_fn_entry.mojo (lane w752): responses, 2-D convolutions, smoothers, waveforms
  mojolearn.signal.more.v1     signal/more_fn_entry.mojo (lane w752b): transforms, peaks, systems
  mojolearn.signal.extra.v1    signal/extra_fn_entry.mojo (lane w804): the rest of scipy.signal
  mojolearn.signal.systems.v1  signal/systems_fn_entry.mojo (lane w804): its system classes

The last four have one instance per column, named at compile time (`comptime if MEMBER_ROUTE_COLUMN_HOST`: a host build never
elaborates the device one). No companion entry. No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from signal.filters_fn_entry import FI_OPERATION_COUNT, FI_ABI, signal_filters_fn_v1
from signal.samples_fn_entry import SM_ABI, SM_OPERATION_COUNT, signal_samples_fn_v1
from signal.more_fn_entry import MO_ABI, MO_OPERATION_COUNT, signal_more_fn_v1  # lane w752b: transforms, peaks, systems
from signal.extra_fn_entry import SE_ABI, SE_OPERATION_COUNT, signal_extra_fn_v1  # lane w804: the rest of scipy.signal
from signal.systems_fn_entry import SY_ABI, SY_OPERATION_COUNT, signal_systems_fn_v1  # lane w804: its system classes

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FILTERS_ROUTE_TABLES = "mojolearn.signal.filters.v1, mojolearn.signal.samples.v1, mojolearn.signal.more.v1, mojolearn.signal.extra.v1, mojolearn.signal.systems.v1"


def fn_filters_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == FI_ABI or table == SM_ABI or table == MO_ABI or table == SE_ABI or table == SY_ABI


def fn_filters_route(table: String) raises -> FunctionRoute:
    """The row of one of the five tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SY_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(signal_systems_fn_v1[False], entry_ref_word(m, v, SY_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(signal_systems_fn_v1[True], entry_ref_word(m, v, SY_OPERATION_COUNT)))
    if table == SE_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(signal_extra_fn_v1[False], entry_ref_word(m, v, SE_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(signal_extra_fn_v1[True], entry_ref_word(m, v, SE_OPERATION_COUNT)))
    if table == FI_ABI:
        return FunctionRoute(EntryRef(signal_filters_fn_v1, entry_ref_word(m, v, FI_OPERATION_COUNT)))
    if table == SM_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(signal_samples_fn_v1[False], entry_ref_word(m, v, SM_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(signal_samples_fn_v1[True], entry_ref_word(m, v, SM_OPERATION_COUNT)))
    if table == MO_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(signal_more_fn_v1[False], entry_ref_word(m, v, MO_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(signal_more_fn_v1[True], entry_ref_word(m, v, MO_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no signal filters row for table '" + table + "'")
