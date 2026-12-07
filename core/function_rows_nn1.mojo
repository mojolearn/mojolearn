# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane NN1 (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the entry tables
`mojolearn.nn.gradcheck.v1` (autograd/session_member.mojo `nn1_gradcheck_entry_v1`: the public function
`ops.gradcheck`) and `mojolearn.nn.batch_source_seal.v1` (`nn1_seal_entry_v1`: the classmethod
`ops.BatchSource.seal`), core/schema/functions/nn_ops.json. The gradcheck entry opens a recording session of this
library's column (HostExec on the CPU library, DeviceExec on a GPU one: `comptime if` inside the entry); the seal is
host file work. Each row is the same entry word on every column. The wiring lane adds the two dispatch lines to
core/function_route.mojo `_rows_route` (nn1-RESULT.md WIRING). No state (a plan holds the row it returns)."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from autograd.session_member import (
    nn1_gradcheck_entry_v1, NN1_GRADCHECK_ABI, NN1_GRADCHECK_OPERATION_COUNT, nn1_seal_entry_v1, NN1_SEAL_ABI,
    NN1_SEAL_OPERATION_COUNT,
)

#: the tables this file routes, for the refusal's words (one line)
comptime FN_NN1_ROUTE_TABLES = "mojolearn.nn.gradcheck.v1, mojolearn.nn.batch_source_seal.v1"


def fn_nn1_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == NN1_GRADCHECK_ABI or table == NN1_SEAL_ABI


def fn_nn1_route(table: String) raises -> FunctionRoute:
    """The row of one of this file's tables on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == NN1_GRADCHECK_ABI:
        return FunctionRoute(EntryRef(nn1_gradcheck_entry_v1, entry_ref_word(m, v, NN1_GRADCHECK_OPERATION_COUNT)))
    if table == NN1_SEAL_ABI:
        return FunctionRoute(EntryRef(nn1_seal_entry_v1, entry_ref_word(m, v, NN1_SEAL_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no neural session row for table '" + table + "'")
