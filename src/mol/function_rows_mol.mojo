# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the method of lines (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.mol.functions.v1`
(mol/mol_entry.mojo; core/schema/functions/pde_lines.json). One entry on every column. Wired in core/function_route_rows.mojo and in the split
library's unit mol (tools/ops/capi_units.json; capi/split/unit_mol.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from mol.mol_entry import MOL_FN_ABI, MOL_FN_OPERATION_COUNT, mol_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MOL_ROUTE_TABLES = "mojolearn.mol.functions.v1"


def fn_mol_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == MOL_FN_ABI


def fn_mol_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.mol.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MOL_FN_ABI:
        return FunctionRoute(EntryRef(mol_fn_entry_v1, entry_ref_word(m, v, MOL_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no method of lines row for table '" + table + "'")
