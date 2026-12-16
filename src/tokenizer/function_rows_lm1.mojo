# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane LM1 (pass 3, 2026-12-07; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.lm_corpus.functions.v1` (tokenizer/corpus_entry.mojo), which answers the public functions
`lm_corpus.prepare`, `lm_corpus.require_vocabulary` and `lm_corpus.tokenizer_for`. One entry on every column and mode:
it selects its column's corpus bodies at compile time (prepare's GPU route under `comptime if` on the column), so the
row has no `comptime if` of its own and no companion (the form of core/function_rows_p3nlme.mojo). The wiring lane adds
the two dispatch lines to core/function_route.mojo `_rows_route` (RESULT "WIRING"). No state (a plan holds the row it
returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from tokenizer.corpus_entry import lm_corpus_entry_v1, LM_CORPUS_ABI, LM_CORPUS_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_LM1_ROUTE_TABLES = "mojolearn.lm_corpus.functions.v1"


def fn_lm1_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == LM_CORPUS_ABI


def fn_lm1_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.lm_corpus.functions.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != LM_CORPUS_ABI:
        raise Error("RuntimeError: mojolearn core: no lm_corpus row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(lm_corpus_entry_v1, entry_ref_word(m, v, LM_CORPUS_OPERATION_COUNT)))
