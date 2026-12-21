# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w550-a17 (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.feature_extraction.text.v1` (tokenizer/text_features_fn_entry.mojo), which answers
`feature_extraction.text.strip_accents_unicode`, `strip_accents_ascii`, `strip_tags` and `utils.murmurhash3_32`. Host
code with no kernel (strings and one integer hash): the same entry on every column and mode, so the row has no
`comptime if` on the column (the form of tokenizer/function_rows_lm1.mojo). No state."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from tokenizer.text_features_fn_entry import textfeat_fn_entry_v1, TEXTFEAT_FN_ABI, TEXTFEAT_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_TEXTFEAT_ROUTE_TABLES = "mojolearn.feature_extraction.text.v1"


def fn_textfeat_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == TEXTFEAT_FN_ABI


def fn_textfeat_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.feature_extraction.text.v1` on this library's column (once per function per process)."""
    if table != TEXTFEAT_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no text functions' row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(textfeat_fn_entry_v1, entry_ref_word(m, v, TEXTFEAT_FN_OPERATION_COUNT)))
