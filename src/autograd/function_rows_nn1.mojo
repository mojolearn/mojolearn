# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane NN1 (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the entry tables
`mojolearn.nn.gradcheck.v1` (autograd/session_member.mojo `nn1_gradcheck_entry_v1`: the public function
`ops.gradcheck`) and `mojolearn.nn.batch_source_seal.v1` (`nn1_seal_entry_v1`: the classmethod
`ops.BatchSource.seal`), core/schema/functions/nn_ops.json. The gradcheck entry opens a recording session of this
library's column (HostExec on the CPU library, DeviceExec on a GPU one: `comptime if` inside the entry); the seal is
host file work. Each row is the same entry word on every column. The wiring lane adds the two dispatch lines to
core/function_route.mojo `_rows_route` (nn1-RESULT.md WIRING). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# the tables' words from the leaf, the entries through the nn stack's seam (sub-lane split-stack-nn: once per
# function plan; the same pointers in the single library)
from autograd.session_words import (
    NN1_GRADCHECK_ABI, NN1_GRADCHECK_OPERATION_COUNT, NN1_SEAL_ABI, NN1_SEAL_OPERATION_COUNT,
)
from autograd.network_fit_words import NETWORK_ABI, NETWORK_OPERATION_COUNT  # lane S7: PINN and DeepONet
from autograd.seam_nnrt_entries import nnrt_entry_network_fn, nnrt_entry_nn1_gradcheck, nnrt_entry_nn1_seal

#: the tables this file routes, for the refusal's words (one line)
comptime FN_NN1_ROUTE_TABLES = "mojolearn.nn.gradcheck.v1, mojolearn.nn.batch_source_seal.v1, mojolearn.neuralops.network.v1"


def fn_nn1_route_serves(table: String) -> Bool:
    """Three compares per table; no state."""
    return table == NN1_GRADCHECK_ABI or table == NN1_SEAL_ABI or table == NETWORK_ABI


def fn_nn1_route(table: String) raises -> FunctionRoute:
    """The row of one of this file's tables on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == NN1_GRADCHECK_ABI:
        return FunctionRoute(EntryRef(nnrt_entry_nn1_gradcheck(), entry_ref_word(m, v, NN1_GRADCHECK_OPERATION_COUNT)))
    if table == NN1_SEAL_ABI:
        return FunctionRoute(EntryRef(nnrt_entry_nn1_seal(), entry_ref_word(m, v, NN1_SEAL_OPERATION_COUNT)))
    if table == NETWORK_ABI:
        return FunctionRoute(EntryRef(nnrt_entry_network_fn(), entry_ref_word(m, v, NETWORK_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no neural session row for table '" + table + "'")
