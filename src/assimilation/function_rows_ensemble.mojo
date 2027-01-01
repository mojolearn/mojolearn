# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the ensemble Kalman methods (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.statespace.ensemble.v1`
(assimilation/ensemble_fn_entry.mojo; core/schema/functions/statespace.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit assimilation (tools/ops/capi_units.json; capi/split/unit_assimilation.mojo). No state."""
from assimilation.ensemble_fn_entry import ENSEMBLE_FN_ABI, ENSEMBLE_FN_OPERATION_COUNT, ensemble_fn_entry_v1
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ENSEMBLE_ROUTE_TABLES = "mojolearn.statespace.ensemble.v1"


def fn_ensemble_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == ENSEMBLE_FN_ABI


def fn_ensemble_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.statespace.ensemble.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ENSEMBLE_FN_ABI:
        return FunctionRoute(EntryRef(ensemble_fn_entry_v1, entry_ref_word(m, v, ENSEMBLE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no ensemble Kalman row for table '" + table + "'")
