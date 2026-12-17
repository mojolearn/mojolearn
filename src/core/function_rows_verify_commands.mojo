# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

LATE-BOUND (lane wire6, wiring W-VC1): the entry drives the core verify, and the core verify plans its function lanes
through core/function_route.mojo, which imports this row: importing the entry here would close the module cycle
function_route -> function_rows_verify_commands -> verify_commands_entry -> verify_profiles / verify_documents /
verify_conformance -> core_verify -> function_route (a cycle can hang the compiler with no message, AGENTS.md part 6).
So the row takes its entry from the leaf core/member_late_entry.mojo under the key VERIFY_COMMANDS_LATE_KEY, published
by the C library (capi `_publish_verify_commands`: at mojolearn_function_find / _describe and mojolearn_verify_run,
before any plan of this table), as the late-bound member families are. No state; once per function per process, at
its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_late_entry import member_late_entry

#: the tables this file routes, for the refusal's words (one line); core/verify_commands_entry.mojo
#: VERIFY_COMMANDS_ABI and VERIFY_COMMANDS_OPERATION_COUNT restated (the entry module is not imported: module note)
comptime FN_VERIFY_COMMANDS_ROUTE_TABLES = "mojolearn.verify_commands.v1"
comptime _VERIFY_COMMANDS_ABI = "mojolearn.verify_commands.v1"
comptime _VERIFY_COMMANDS_OPERATION_COUNT = 20
#: the key the entry is published under in core/member_late_entry.mojo (no member family is negative)
comptime VERIFY_COMMANDS_LATE_KEY = -1001


def fn_verify_commands_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == _VERIFY_COMMANDS_ABI


def fn_verify_commands_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == _VERIFY_COMMANDS_ABI:
        var route = FunctionRoute(EntryRef(member_late_entry(VERIFY_COMMANDS_LATE_KEY, "verify commands"),
                                           entry_ref_word(m, v, _VERIFY_COMMANDS_OPERATION_COUNT)))
        route.runs_calls = True
        return route^
    raise Error("RuntimeError: mojolearn core: no verify-commands row for table '" + table + "'")
