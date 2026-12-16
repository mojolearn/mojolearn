# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane lm2b (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.byte_lm.functions.v1`, which answers `SmallByteLanguageModelTrainer.parameter_registry` and its alias
`LanguageModelTrainer.parameter_registry` (core/schema/functions/lm_byte.json). One entry on every column
(training/byte_lm_fn_entry.mojo `byte_lm_fn_v1`: a walk over the model's structure, no device work). No companion
entry. The wiring lane adds the import and the dispatch lines to core/function_route.mojo `_rows_route` (lm2b RESULT
"WIRING"). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from training.byte_lm_fn_entry import BYTE_LM_FN_ABI, BYTE_LM_FN_OPERATION_COUNT, byte_lm_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_LM2B_ROUTE_TABLES = "mojolearn.byte_lm.functions.v1"


def fn_lm2b_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == BYTE_LM_FN_ABI


def fn_lm2b_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.byte_lm.functions.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != BYTE_LM_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no byte LM function row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(byte_lm_fn_v1, entry_ref_word(m, v, BYTE_LM_FN_OPERATION_COUNT)))
