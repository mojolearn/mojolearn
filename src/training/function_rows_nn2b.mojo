# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane NN2b OPTIM-FN (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one entry
table, ONE core entry for both columns, which runs its work on the training image's own tables of THIS library's
column, lent by address (the plan keeps each `NativeDescriptorCall`):

  mojolearn.training.functions.v1   training/fn_entry_nn2b.mojo `nn2b_fn_entry_v1`
      address 4  the neural primitive table   training/host/native_primitive_dispatch.mojo `host_primitive_v1` (CPU
                                              column), training/native_primitive_dispatch.mojo `native_primitive_v1`
                                              (a GPU column)
      address 5  the optimizer native table   training/host/optimizer_native.mojo `optimizer_host_v1`,
                                              training/optimizer_native_gpu.mojo `optimizer_gpu_v1`
      address 6  the sequence table           sequence/model_host_dispatch.mojo / sequence/model_device_dispatch.mojo
                                              `model_native_v1` (as core/member_route_rows_fam2g.mojo lends them)

These are the tables the Python doors call on the same column (bits: the same operations on the same words). The
wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (nn2b-RESULT.md WIRING). No state
(a plan holds the row it returns); once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from training.fn_entry_nn2b_words import NN2B_FN_ABI, NN2B_FN_OPERATION_COUNT
from autograd.import_entry_nn2b2_words import NN2B2_IMPORT_ABI, NN2B2_IMPORT_OPERATION_COUNT
# the stack's tables (the column's, chosen inside each getter) through the nn stack's seam (sub-lane split-stack-nn:
# once per function plan; the same pointers in the single library)
from autograd.seam_nnrt_entries import (
    nnrt_entry_nn2b_fn, nnrt_entry_train_primitive, nnrt_entry_optimizer, nnrt_entry_seq_ops,
    nnrt_entry_nn2b2_import,
)

#: the tables this file routes, for the refusal's words (one line). Lane nn2b2: the import functions' table
#: (autograd/import_entry_nn2b2.mojo: import_model, importers.onnx.read), one entry for both columns (the session's
#: executor chosen inside by MEMBER_ROUTE_COLUMN_HOST); no companion table.
comptime FN_NN2B_ROUTE_TABLES = "mojolearn.training.functions.v1, mojolearn.nn.import.v1"

#: The address slots of the request that receive the column's tables (training/fn_entry_nn2b.mojo _A_PRIM, _A_OPT,
#: _A_SEQ).
comptime _PRIMITIVE_SLOT = 4
comptime _OPTIMIZER_SLOT = 5
comptime _SEQUENCE_SLOT = 6


def fn_nn2b_route_serves(table: String) -> Bool:
    """Two compares; no state."""
    return table == NN2B_FN_ABI or table == NN2B2_IMPORT_ABI


def fn_nn2b_route(table: String) raises -> FunctionRoute:
    """The row of the training functions' table on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == NN2B_FN_ABI:
        var route = FunctionRoute(EntryRef(nnrt_entry_nn2b_fn(), entry_ref_word(m, v, NN2B_FN_OPERATION_COUNT)))
        route.companion(_PRIMITIVE_SLOT, nnrt_entry_train_primitive())
        route.companion(_OPTIMIZER_SLOT, nnrt_entry_optimizer())
        # lane w981: the table's layer operations (the entry calls SEQ_CROSS_ENTROPY and SEQ_LAYER_NORM on it)
        route.companion(_SEQUENCE_SLOT, nnrt_entry_seq_ops())
        return route^
    if table == NN2B2_IMPORT_ABI:
        return FunctionRoute(EntryRef(nnrt_entry_nn2b2_import(), entry_ref_word(m, v, NN2B2_IMPORT_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no NN2b function row for table '" + table + "'")
