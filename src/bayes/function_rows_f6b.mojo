# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F6B FN-BAYESCHEM (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the
typed function entries of the bayes, chem and geostat families (the "Ed" families of
docs/plans/C_LIBRARY_PASS3_SPEC.md 4.1: a device entry and a host RUN; each typed entry holds its door's sequence):

  mojolearn.bayes.functions.v1    bayes/host_entry.mojo `bayes_fn_v1`       rhat, ess, mcse, summary
  mojolearn.chem.functions.v1     chem/host_entry.mojo `chem_fn_v1`         read_smiles .. maxmin_pick
  mojolearn.geostat.functions.v1  geostat/host_entry.mojo `geostat_fn_v1`   vario_estimate, standard_bins

Each typed entry is ONE core entry for both columns: on the CPU column it runs the family's host RUN; on a GPU column
the row names the family's device typed table (the same entry the family's GPU image publishes to the Python door:
bayes/native_entry.mojo `bayes_native_v1`, chem/native_entry.mojo `chem_native_v1`, geostat/native_entry.mojo
`geostat_native_v1`) by address as a COMPANION, and the typed entry hands it the same request words the door hands it
(bits as the door's on that column). The wiring lane adds the two dispatch lines to core/function_route.mojo
`_rows_route` (p3-f6b-RESULT.md WIRING LINES). No state (a plan holds the row it returns).
"""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.native_descriptor_abi import NativeDescriptorCall
from bayes.host_entry import bayes_fn_v1, BAYES_FN_ABI, BAYES_FN_OPERATION_COUNT, BAYES_FN_DEVICE_SLOT
from chem.host_entry import chem_fn_v1, CHEM_FN_ABI, CHEM_FN_OPERATION_COUNT, CHEM_FN_DEVICE_SLOT
from geostat.host_entry import geostat_fn_v1, GEOSTAT_FN_ABI, GEOSTAT_FN_OPERATION_COUNT, GEOSTAT_FN_DEVICE_SLOT
# the device typed tables (elaborated only on a GPU column: the `comptime if` below names them nowhere else)
from bayes.native_entry import bayes_native_v1
from chem.native_entry import chem_native_v1
from geostat.native_entry import geostat_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F6B_ROUTE_TABLES = "mojolearn.bayes.functions.v1, mojolearn.chem.functions.v1, mojolearn.geostat.functions.v1"


def fn_f6b_route_serves(table: String) -> Bool:
    """Three compares per table; no state."""
    return table == BAYES_FN_ABI or table == CHEM_FN_ABI or table == GEOSTAT_FN_ABI


def _row(entry: NativeDescriptorCall, operations: Int, device_slot: Int, device: NativeDescriptorCall) -> FunctionRoute:
    """A typed entry's row on a GPU column: the entry, and the family's device table at address `device_slot`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = FunctionRoute(EntryRef(entry, entry_ref_word(m, v, operations)))
    route.companion(device_slot, device)
    return route^


def fn_f6b_route(table: String) raises -> FunctionRoute:
    """The row of one of this file's tables on this library's column (once per function per process, at its
    plan)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # the CPU column names no device table (the slot stays 0; the device tables are not elaborated here)
        if table == BAYES_FN_ABI:
            return _host_row(bayes_fn_v1, BAYES_FN_OPERATION_COUNT)
        if table == CHEM_FN_ABI:
            return _host_row(chem_fn_v1, CHEM_FN_OPERATION_COUNT)
        if table == GEOSTAT_FN_ABI:
            return _host_row(geostat_fn_v1, GEOSTAT_FN_OPERATION_COUNT)
    else:
        if table == BAYES_FN_ABI:
            return _row(bayes_fn_v1, BAYES_FN_OPERATION_COUNT, BAYES_FN_DEVICE_SLOT, bayes_native_v1)
        if table == CHEM_FN_ABI:
            return _row(chem_fn_v1, CHEM_FN_OPERATION_COUNT, CHEM_FN_DEVICE_SLOT, chem_native_v1)
        if table == GEOSTAT_FN_ABI:
            return _row(geostat_fn_v1, GEOSTAT_FN_OPERATION_COUNT, GEOSTAT_FN_DEVICE_SLOT, geostat_native_v1)
    raise Error("RuntimeError: mojolearn core: no bayes / chem / geostat function row for table '" + table + "'")


def _host_row(entry: NativeDescriptorCall, operations: Int) -> FunctionRoute:
    """A typed entry's row on the CPU column: the entry alone."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(entry, entry_ref_word(m, v, operations)))
