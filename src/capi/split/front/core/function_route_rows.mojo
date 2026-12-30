# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTION ROUTE ROWS OF THE SPLIT C LIBRARY (lane split-build, 2026-12-08): staged over
core/function_route_rows.mojo by `tools/ops/capi_build.sh --split` (tools/ops/capi_split.py `stage`), and ONLY there.
The same name, `function_rows_route(table)`, and the same answer: the route of the table from the rows that hold it,
which in a split build are in the table's family unit (core/split_unit.mojo SPLIT_OP_FN_ROUTE). core/function_route.mojo
(the plan table, the call, the sizing) is the same file in both builds and calls this ONCE PER FUNCTION PER PROCESS.
"""
from core.member_route_rule import member_route_column_name
from core.function_route_type import FunctionRoute
from core.split_unit_fn import split_unit_function_route
# GENERATED into the split stage by tools/ops/capi_split.py from tools/ops/capi_units.json and the rows files'
# FN_*_ROUTE_TABLES words: which unit holds a table, and every routed table (the refusal's words)
from core.split_unit_map_tables import split_unit_of_table, SPLIT_ROUTED_TABLES
# the FRONT's own rows (tools/ops/capi_units.json "front" "function_rows"): the verify subcommands' table, whose row
# imports no entry (its entry is late-bound: core/function_rows_verify_commands.mojo module note)
from core.function_rows_verify_commands import fn_verify_commands_route_serves, fn_verify_commands_route


def function_rows_unit(table: String) raises -> Int:
    """The library unit whose rows hold `table` (core/split_unit_map_tables.mojo), -1 for the front's own and for a table
    no unit holds (lane w1110; core/function_route_rows.mojo's form answers -1): what a session is told when it asks
    which unit holds a function, so that it asks that unit for the function's derivative rule
    (capi/mojolearn_core_capi.mojo `_function_reads_inside`, core/rule_route.mojo RULE_UNIT_OF). Once per function path
    per session that asks a gradient of it; one pass of the generated map."""
    if fn_verify_commands_route_serves(table):
        return -1
    return split_unit_of_table(table)


def function_rows_route(table: String) raises -> FunctionRoute:
    """The route of `table` on this library's column: the front's own rows, else asked of the unit whose rows hold
    it, else the single library's refusal naming the routed tables."""
    if fn_verify_commands_route_serves(table):
        return fn_verify_commands_route(table)
    var unit = split_unit_of_table(table)
    if unit < 0:
        return FunctionRoute.refused("NotImplementedError: mojolearn core: the function entry table '" + table
            + "' has no route in this library (" + member_route_column_name() + "); routed: " + SPLIT_ROUTED_TABLES)
    return split_unit_function_route(unit, table)
