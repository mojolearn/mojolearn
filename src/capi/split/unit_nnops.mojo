# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL LAYER OPERATIONS STACK UNIT of the split C library (lane w981, 2026-12-28: cut out of the nnseq unit,
whose host compile took 395 s; capi/split/unit_nnseq.mojo CUT ON 2026-12-28; core/split_unit.mojo): the sequence model
table's LAYER OPERATIONS (sequence/model_host_dispatch.mojo and sequence/model_device_dispatch.mojo
`model_native_v1[MODEL_TABLE_OPS]`: LayerNorm, the MoE block's forward and backward, the class-code cross entropy and,
on a GPU column, the resident tensor operations), reached by the nnlayer unit's LayerNorm and MoE rows
(sequence/member_route_rows_nn2a.mojo, x_cnn/member_route_rows_nngraph.mojo) and by the training functions' route
(training/function_rows_nn2b.mojo: its sequence companion) through their COARSE call only (core/seam_ids_nnrt.mojo THE
RULE): the entry, once per route or function plan. It serves no member family and no function table of its own
(tools/ops/capi_units.json "nnops"). Exports `mjunit_nnops_v1` only.

WHAT A CALL PAYS. Nothing new: a route or a function plan asks for this entry once, as it asked for the one table; a
layer's forward or backward is the indirect call through its EntryRef it was, with fewer compares before its
operation.

This root imports the stack's modules DIRECTLY (never autograd/seam_nnrt_entries.mojo, whose split form calls the stack
units). State (Care, a second binary): none of its own. The entry was compiled into the nnseq unit and is compiled
into this one instead, once per column as before; the MoE resident weights and the sequence context its device
operations use are named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNOPS
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_OPS
from sequence.neural_model_ops import MODEL_TABLE_OPS


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit on its column: the same name
    autograd/seam_nnrt_entries.mojo's single form returns."""
    # Each column's form is imported inside its own branch, never at module level (capi/split/unit_nnseq.mojo says why)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.model_host_dispatch import model_native_v1 as _seq_model_host_v1
        if which == NNRT_ENTRY_SEQ_OPS:
            return _seq_model_host_v1[MODEL_TABLE_OPS]
    else:
        from sequence.model_device_dispatch import model_native_v1 as _seq_model_device_v1
        if which == NNRT_ENTRY_SEQ_OPS:
            return _seq_model_device_v1[MODEL_TABLE_OPS]
    raise split_not_here("nnops", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnops", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNOPS, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnops")
        raise split_not_here("nnops", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnops_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
