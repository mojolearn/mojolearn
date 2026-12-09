# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane custom-evidence (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one table.

  mojolearn.model_verify.v1         core/model_verify_entry.mojo: verify_model (the old package's `verify-model`:
                                    a saved model run once on this library's column, its report and, against the
                                    expected report or the sidecar, each output's MATCH or DIFFER). Host driver over
                                    the column's own session and Sequential entries: the same entry on every column
                                    and mode, no companion.

The wiring lane adds the dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/custom-evidence-RESULT.md). No state; once per function per process, at its
plan."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from autograd.model_verify_entry import model_verify_fn_entry_v1, MODEL_VERIFY_ABI, MODEL_VERIFY_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CUSTOM_EVIDENCE_ROUTE_TABLES = "mojolearn.model_verify.v1"


def fn_custom_evidence_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == MODEL_VERIFY_ABI


def fn_custom_evidence_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MODEL_VERIFY_ABI:
        return FunctionRoute(EntryRef(model_verify_fn_entry_v1, entry_ref_word(m, v, MODEL_VERIFY_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no custom-evidence row for table '" + table + "'")
