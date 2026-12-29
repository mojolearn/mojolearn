# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BLOCK LAYERS' STACK UNIT of the split C library (audit w981a, 2026-12-28: out of the lmcausal and nnsession units,
which each compiled these tables; core/split_unit.mojo): the kernel tables a neural block and a CausalLM call per layer
(mamba/nn_block_entries.mojo): the Mamba block and Transformer block tables, the CPU column's fixed15_v1 layer and
inference primitives, a GPU column's Transformer and Mamba session entries, the resident Mamba decode sessions among them
(lane w1083: mamba/native_decode_dispatch.mojo). The Mamba state table is the nnkern unit's
and a GPU column's primitives the nntrain unit's, as before. It serves no member family and no function table
(tools/ops/capi_units.json "nnblocks"). Exports `mjunit_nnblocks_v1` only.

WHAT A CALL PAYS. Nothing is looked up per layer or token: a block asks for its entries at its construction and a model
once per build, keeps them in its record, and calls them through it (one indirect call per layer call).

State (Care, a second binary): none of its own; the session registries, the program caches and the device contexts are
the named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNBLOCKS
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_MAMBA_BLOCK, NNRT_ENTRY_TRANSFORMER_BLOCK, NNRT_ENTRY_HOST_LAYER15,
    NNRT_ENTRY_HOST_PRIMITIVE, NNRT_ENTRY_SESSIONS_TRANSFORMER, NNRT_ENTRY_SESSIONS_MAMBA, NNRT_ENTRY_MAMBA_DECODE,
    NNRT_ENTRY_MAMBA_DECODE_STEP, NNRT_ENTRY_MAMBA_DECODE_RUN,
)


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit on its column: the same names
    autograd/seam_nnrt_entries.mojo's single form returns, each imported only inside its column's branch
    (capi/split/unit_nnkern.mojo's form)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from mamba.host.native_block_dispatch import mamba_host_block_v1
        from transformer.host.native_block_dispatch import transformer_host_block_v1
        from training.neural_host_dispatch import neural_host_dispatch
        if which == NNRT_ENTRY_TRANSFORMER_BLOCK:
            return transformer_host_block_v1
        if which == NNRT_ENTRY_MAMBA_BLOCK:
            return mamba_host_block_v1
        if which == NNRT_ENTRY_HOST_LAYER15:
            return neural_host_dispatch[2]
        if which == NNRT_ENTRY_HOST_PRIMITIVE:
            return neural_host_dispatch[0]
    else:
        from mamba.native_block_dispatch import mamba_block_v1
        from transformer.native_block_dispatch import transformer_block_v1
        from transformer.causal_session_entry import causal_sessions_transformer_v1
        from mamba.causal_session_entry import causal_sessions_mamba_v1
        from mamba.native_decode_dispatch import (
            mamba_decode_sessions_v1, mamba1_decode_step_v1, mamba2_decode_step_v1, mamba3_decode_step_v1,
            mamba1_decode_run_v1, mamba2_decode_run_v1, mamba3_decode_run_v1,
        )
        if which == NNRT_ENTRY_TRANSFORMER_BLOCK:
            return transformer_block_v1
        if which == NNRT_ENTRY_MAMBA_BLOCK:
            return mamba_block_v1
        if which == NNRT_ENTRY_SESSIONS_TRANSFORMER:
            return causal_sessions_transformer_v1
        if which == NNRT_ENTRY_SESSIONS_MAMBA:
            return causal_sessions_mamba_v1
        if which == NNRT_ENTRY_MAMBA_DECODE:
            return mamba_decode_sessions_v1
        # audit w1083a: a session's token entries, by kind (0 Mamba1, 1 Mamba2, 2 Mamba3)
        if which == NNRT_ENTRY_MAMBA_DECODE_STEP:
            return mamba1_decode_step_v1
        if which == NNRT_ENTRY_MAMBA_DECODE_STEP + 1:
            return mamba2_decode_step_v1
        if which == NNRT_ENTRY_MAMBA_DECODE_STEP + 2:
            return mamba3_decode_step_v1
        if which == NNRT_ENTRY_MAMBA_DECODE_RUN:
            return mamba1_decode_run_v1
        if which == NNRT_ENTRY_MAMBA_DECODE_RUN + 1:
            return mamba2_decode_run_v1
        if which == NNRT_ENTRY_MAMBA_DECODE_RUN + 2:
            return mamba3_decode_run_v1
    raise split_not_here("nnblocks", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnblocks", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNBLOCKS, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnblocks")
        raise split_not_here("nnblocks", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnblocks_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
