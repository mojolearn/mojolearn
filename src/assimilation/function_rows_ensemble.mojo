# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of data assimilation (core/function_route.mojo THE ROUTE ROWS): the entry tables `mojolearn.statespace.ensemble.v1`
(assimilation/ensemble_fn_entry.mojo; core/schema/functions/statespace.json) and `mojolearn.statespace.variational.v1`
(assimilation/variational_fn_entry.mojo; core/schema/functions/statespace_variational.json). One entry each on every column, which runs on the column's own
device. Wired in core/function_route_rows.mojo and in the split library's unit assimilation (tools/ops/capi_units.json; capi/split/unit_assimilation.mojo).
No state."""
from assimilation.ensemble_fn_entry import ENSEMBLE_FN_ABI, ENSEMBLE_FN_OPERATION_COUNT, ensemble_fn_entry_v1
from assimilation.variational_fn_entry import VARIATIONAL_FN_ABI, VARIATIONAL_FN_OPERATION_COUNT, variational_fn_entry_v1
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ENSEMBLE_ROUTE_TABLES = "mojolearn.statespace.ensemble.v1, mojolearn.statespace.variational.v1"


def fn_ensemble_route_serves(table: String) -> Bool:
    """Two compares; no state."""
    return table == ENSEMBLE_FN_ABI or table == VARIATIONAL_FN_ABI


def fn_ensemble_route(table: String) raises -> FunctionRoute:
    """The row of one of the two tables (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ENSEMBLE_FN_ABI:
        return FunctionRoute(EntryRef(ensemble_fn_entry_v1, entry_ref_word(m, v, ENSEMBLE_FN_OPERATION_COUNT)))
    if table == VARIATIONAL_FN_ABI:
        return FunctionRoute(EntryRef(variational_fn_entry_v1, entry_ref_word(m, v, VARIATIONAL_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no data assimilation row for table '" + table + "'")
