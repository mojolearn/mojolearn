# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane NEW-SIGNAL (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.signal.spectral.v1` (signal/spectral_entry.mojo: dpss, psd_array_multitaper, multitaper_ftest,
lombscargle, lombscargle_model, lombscargle_false_alarm_probability). The CPU column compiles the host entry
(signal/host/spectral_entry_host.mojo), a GPU column the device entry (signal/device/spectral_entry_device.mojo):
`comptime if MEMBER_ROUTE_COLUMN_HOST`, so a host build never elaborates the device file. No companion entry and no
OR words. The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/new-signal-RESULT.md). No state (a plan holds the row it returns).

Lane w752 (2026-12-23) adds `mojolearn.signal.filters.v1` (signal/filters_fn_entry.mojo: filter designs and forms, host
arithmetic on a filter's own numbers, so the one entry serves every column) and `mojolearn.signal.samples.v1`
(signal/samples_fn_entry.mojo: responses, 2-D convolutions, smoothers and waveforms, one instance per column, named at
compile time)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from signal.spectral_entry import SIGNAL_SPECTRAL_ABI, SIGNAL_SPECTRAL_OPERATION_COUNT
from signal.host.spectral_entry_host import signal_spectral_host_v1
from signal.device.spectral_entry_device import signal_spectral_device_v1
from signal.filters_fn_entry import FILTERS_OPERATION_COUNT, FILTERS_ABI, signal_filters_fn_v1
from signal.samples_fn_entry import SAMPLES_ABI, SAMPLES_OPERATION_COUNT, signal_samples_fn_v1
from signal.more_fn_entry import MORE_ABI, MORE_OPERATION_COUNT, signal_more_fn_v1  # lane w752b: transforms, peaks, systems

#: the tables this file routes, for the refusal's words (one line)
comptime FN_NEW_SIGNAL_ROUTE_TABLES = "mojolearn.signal.spectral.v1, mojolearn.signal.filters.v1, mojolearn.signal.samples.v1, mojolearn.signal.more.v1"


def fn_new_signal_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == SIGNAL_SPECTRAL_ABI or table == FILTERS_ABI or table == SAMPLES_ABI or table == MORE_ABI


def fn_new_signal_route(table: String) raises -> FunctionRoute:
    """The row of one of the four tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == FILTERS_ABI:
        return FunctionRoute(EntryRef(signal_filters_fn_v1, entry_ref_word(m, v, FILTERS_OPERATION_COUNT)))
    if table == SAMPLES_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(signal_samples_fn_v1[False], entry_ref_word(m, v, SAMPLES_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(signal_samples_fn_v1[True], entry_ref_word(m, v, SAMPLES_OPERATION_COUNT)))
    if table == MORE_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(signal_more_fn_v1[False], entry_ref_word(m, v, MORE_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(signal_more_fn_v1[True], entry_ref_word(m, v, MORE_OPERATION_COUNT)))
    if table != SIGNAL_SPECTRAL_ABI:
        raise Error("RuntimeError: mojolearn core: no signal spectral row for table '" + table + "'")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return FunctionRoute(EntryRef(signal_spectral_host_v1, entry_ref_word(m, v, SIGNAL_SPECTRAL_OPERATION_COUNT)))
    else:
        return FunctionRoute(EntryRef(signal_spectral_device_v1,
                                      entry_ref_word(m, v, SIGNAL_SPECTRAL_OPERATION_COUNT)))
