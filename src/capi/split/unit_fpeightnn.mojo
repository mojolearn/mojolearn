# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REDUCED-FORMAT MODEL UNIT of the split C library (unit `fpeightnn`: a unit name holds letters only; lane w951,
2026-12-26, FP8; lane w970, 2026-12-27, every operand format: the unit keeps its name, which the split build, its
generated tables and the unit map derive names from; core/split_unit.mojo; docs/plans/OPEN_WORK_0.9.2.md section E1c,
phase 2): the model tables that serve the multi-layer perceptron's fit and predict with reduced-format operands in the
layer products (sequence/fp8_model_host_dispatch.mojo and sequence/fp8_model_device_dispatch.mojo
`fp8_model_native_v1` and its siblings, one a format: the family's one fit loop, sequence/mlp_fit.mojo
`mlp_fit_step`, instantiated with sequence/operand_mlp_step.mojo `MLPStepOperands[FORMAT]`), reached by the nnmodels
unit's member through its one COARSE call (core/seam_ids_fp8nn.mojo: a table's entry, once a fit or predict call of a
model built with operand_format 'fp8', 'bfloat16', 'float16', 'fp4', 'int8' or 'int15'). It serves no member family
and no function table of its own (tools/ops/capi_units.json "fpeightnn"). Exports `mjunit_fpeightnn_v1` only.

WHY A UNIT OF ITS OWN (Andrew, 2026-12-26: things are kept separate for compilation). Its closure is the neural
stack's fit loop and executor AND phase 1's FP8 files (gemm/fp8_cells.mojo, gemm/fp8_device.mojo,
gemm/host/fp8_host.mojo, gemm/mx_cells.mojo). Held by the float32 model unit (nnseq), every FP8 edit would rebuild the
float32 model table and make its tests stale; held by phase 1's unit (fpeight), every edit of the neural stack would
rebuild linalg.matmul_fp8's library and make its verify tests stale. Here an edit of an FP8 file rebuilds this unit (and
unit fpeight for a phase 1 file), an edit of the fit loop rebuilds this unit beside the float32 units that hold the
loop, and no float32 unit imports an FP8 file.

This root imports the stack's modules DIRECTLY (never sequence/seam_fp8_model.mojo, whose split form calls this unit).
State: none of its own; the device contexts, the resident store and the member store are named shared slots every
image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_FPEIGHTNN
from core.seam_ids_fp8nn import (
    SEAM_FP8NN_ENTRY, FP8NN_ENTRY_MLP_BF16, FP8NN_ENTRY_MLP_F16, FP8NN_ENTRY_MLP_FP4, FP8NN_ENTRY_MLP_INT15,
    FP8NN_ENTRY_MLP_INT8, FP8NN_ENTRY_MLP_MODEL,
)


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_fp8nn.mojo FP8NN_ENTRY_*) of this unit on its column: the same name
    sequence/seam_fp8_model.mojo's single form returns."""
    # Each column's form is imported inside its own branch (function-local, capi/split/unit_nnseq.mojo's form), never at
    # module level: a module-level import is parsed and type-checked on every column, and the device form reaches the
    # device executor and the GPU modules the host form does not.
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.fp8_model_host_dispatch import (
            fp8_model_native_v1 as _fp8_model_host_v1, bf16_model_native_v1 as _bf16_model_host_v1,
            f16_model_native_v1 as _f16_model_host_v1, fp4_model_native_v1 as _fp4_model_host_v1,
            int8_model_native_v1 as _int8_model_host_v1, int15_model_native_v1 as _int15_model_host_v1,
        )
        if which == FP8NN_ENTRY_MLP_MODEL:
            return _fp8_model_host_v1
        if which == FP8NN_ENTRY_MLP_BF16:
            return _bf16_model_host_v1
        if which == FP8NN_ENTRY_MLP_F16:
            return _f16_model_host_v1
        if which == FP8NN_ENTRY_MLP_FP4:
            return _fp4_model_host_v1
        if which == FP8NN_ENTRY_MLP_INT8:
            return _int8_model_host_v1
        if which == FP8NN_ENTRY_MLP_INT15:
            return _int15_model_host_v1
    else:
        from sequence.fp8_model_device_dispatch import (
            fp8_model_native_v1 as _fp8_model_device_v1, bf16_model_native_v1 as _bf16_model_device_v1,
            f16_model_native_v1 as _f16_model_device_v1, fp4_model_native_v1 as _fp4_model_device_v1,
            int8_model_native_v1 as _int8_model_device_v1, int15_model_native_v1 as _int15_model_device_v1,
        )
        if which == FP8NN_ENTRY_MLP_MODEL:
            return _fp8_model_device_v1
        if which == FP8NN_ENTRY_MLP_BF16:
            return _bf16_model_device_v1
        if which == FP8NN_ENTRY_MLP_F16:
            return _f16_model_device_v1
        if which == FP8NN_ENTRY_MLP_FP4:
            return _fp4_model_device_v1
        if which == FP8NN_ENTRY_MLP_INT8:
            return _int8_model_device_v1
        if which == FP8NN_ENTRY_MLP_INT15:
            return _int15_model_device_v1
    raise split_not_here("fpeightnn", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FP8NN_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("fpeightnn", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_FPEIGHTNN, aa, na)
    else:
        # this unit serves no family, function table or verify test (tools/ops/capi_units.json "fpeightnn")
        raise split_not_here("fpeightnn", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_fpeightnn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
