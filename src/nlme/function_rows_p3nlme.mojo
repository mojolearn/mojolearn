# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane N-NLME (pass 3, 2026-12-06; core/function_route.mojo THE ROUTE ROWS): the entry
table `mojolearn.pharmacometrics.nmtran.v1` (nlme/nmtran_entry.mojo), which answers the public function
`pharmacometrics.read_nmtran` (an NM-TRAN control stream's specification). The entry is host code with no kernel
(a text parse, as the Python door runs it on every installation): the same entry on every column and mode, so the row
has no `comptime if` on the column and no companion (the form of core/function_rows_formats.mojo). The wiring lane
adds the two dispatch lines to core/function_route.mojo `_rows_route` (RESULT "WIRING LINES"). No state (a plan
holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from nlme.nmtran_entry import nmtran_entry_v1, NMTRAN_ABI, NMTRAN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_P3NLME_ROUTE_TABLES = "mojolearn.pharmacometrics.nmtran.v1"


def fn_p3nlme_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == NMTRAN_ABI


def fn_p3nlme_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.pharmacometrics.nmtran.v1` on this library's column (once per function per process, at
    its plan)."""
    if table != NMTRAN_ABI:
        raise Error("RuntimeError: mojolearn core: no NM-TRAN row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(nmtran_entry_v1, entry_ref_word(m, v, NMTRAN_OPERATION_COUNT)))
