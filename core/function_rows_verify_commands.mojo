# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane core-verify-commands (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one
table.

  mojolearn.verify_commands.v1      core/verify_commands_entry.mojo: the old `python -m mojolearn` verify subcommands
                                    not yet in core (verify_lanes, verify_tamper_test, verify_cross_check,
                                    verify_compare, verify_commitment, verify_challenge, verify_report, verify_env,
                                    verify_check_fixture, verify_install_reference, verify_identity, verify_generation,
                                    verify_causal_lm, verify_graph, verify_distributed_program,
                                    verify_partitioned_program, conformance_export, conformance_validate,
                                    conformance_diff). Host drivers over the column's own core verify and model entries:
                                    the same entry on every column and mode, no companion.

The wiring lane adds the dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/core-verify-commands-RESULT.md). No state; once per function per process, at its
plan."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.verify_commands_entry import (
    verify_commands_fn_entry_v1, VERIFY_COMMANDS_ABI, VERIFY_COMMANDS_OPERATION_COUNT,
)

#: the tables this file routes, for the refusal's words (one line)
comptime FN_VERIFY_COMMANDS_ROUTE_TABLES = "mojolearn.verify_commands.v1"


def fn_verify_commands_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == VERIFY_COMMANDS_ABI


def fn_verify_commands_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == VERIFY_COMMANDS_ABI:
        return FunctionRoute(EntryRef(verify_commands_fn_entry_v1,
                                      entry_ref_word(m, v, VERIFY_COMMANDS_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no verify-commands row for table '" + table + "'")
