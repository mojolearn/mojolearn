# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL KERNEL TABLES STACK UNIT of the split C library (cut out of the nnrt unit, 2026-12-15;
capi/split/unit_nnrt.mojo THE FOUR NEURAL STACK UNITS; core/split_unit.mojo): the x_cnn table (x_cnn/host/
entry_runs_host.mojo, x_cnn/entry_runs.mojo), the mamba state table (mamba/host/native_block_dispatch.mojo,
mamba/native_state_dispatch.mojo) and the x_sequence glue table (sequence/xseq_glue_host.mojo,
sequence/xseq_glue_device.mojo), reached by the family units (nnlayer, nnsession, nnmodels, series) through their
COARSE calls only (core/seam_ids_nnrt.mojo THE RULE): a route's entry, once per route. No closure of theirs holds
autograd/model_execution.mojo (the callers of `model_fit`, the nnseq unit's) or autograd/program_runtime.mojo (the
program fits, the nnrt and nnseq units').
It serves no member family and no function table of its own (tools/ops/capi_units.json "nnkern"). Exports
`mjunit_nnkern_v1` only.

This root imports the stack's modules DIRECTLY (never autograd/seam_nnrt_entries.mojo, whose split form calls the stack
units). State: none of its own; the device contexts and stores are named shared slots every image reads
(core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNKERN
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_XSEQ_GLUE, NNRT_ENTRY_XCNN, NNRT_ENTRY_MAMBA_STATE


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit on its column: the same names
    autograd/seam_nnrt_entries.mojo's single form returns."""
    # Each column's forms are imported inside its own branch, never at module level (capi/split/unit_nntrain.mojo says
    # why and what it cost): the three device forms reach 90 modules (39k lines) the host forms do not.
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.xseq_glue_host import x_sequence_glue_host_v1
        from x_cnn.host.entry_runs_host import x_cnn_host_entry_v1
        from mamba.host.native_block_dispatch import mamba_host_state_v1
        if which == NNRT_ENTRY_XSEQ_GLUE:
            return x_sequence_glue_host_v1
        if which == NNRT_ENTRY_XCNN:
            return x_cnn_host_entry_v1
        if which == NNRT_ENTRY_MAMBA_STATE:
            return mamba_host_state_v1
    else:
        from sequence.xseq_glue_device import x_sequence_glue_device_v1
        from x_cnn.entry_runs import x_cnn_entry_v1
        from mamba.native_state_dispatch import mamba_state_v1
        if which == NNRT_ENTRY_XSEQ_GLUE:
            return x_sequence_glue_device_v1
        if which == NNRT_ENTRY_XCNN:
            return x_cnn_entry_v1
        if which == NNRT_ENTRY_MAMBA_STATE:
            return mamba_state_v1
    raise split_not_here("nnkern", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnkern", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNKERN, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnkern")
        raise split_not_here("nnkern", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnkern_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
