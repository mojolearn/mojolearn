# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REDUCED-FORMAT MODEL UNIT of the split C library (unit `operandsnn`; lane w951, 2026-12-26, FP8; lane w970,
2026-12-27, every reduced operand format; core/split_unit.mojo; docs/plans/OPEN_WORK_0.9.2.md section E1c,
phase 2): the model tables that serve the multi-layer perceptron's fit and predict with reduced-format operands in the
layer products (sequence/operand_model_entries.mojo `operand_model_native_v1[word]`, one instantiation a format: the
family's one fit loop, sequence/mlp_fit.mojo `mlp_fit_step`, with sequence/operand_mlp_step.mojo
`MLPStepOperands[FORMAT]`), reached by the nnmodels unit's member through its one COARSE call
(core/seam_ids_operandsnn.mojo: a table's entry, once a fit or predict call of a model built with a reduced
operand_format). WHICH FORMATS: the rows of core/operand_formats.mojo whose unit is the reduced formats' (lane w972: the
one table; this root names none, and a new reduced format adds no line here). It serves no member family and no function
table of its own (tools/ops/capi_units.json "operandsnn"). Exports `mjunit_operandsnn_v1` only.

WHY A UNIT OF ITS OWN (Andrew, 2026-12-26: things are kept separate for compilation). Its closure is the neural
stack's fit loop and executor AND phase 1's reduced-format files (gemm/operand_cells.mojo, gemm/operand_device.mojo,
gemm/host/operand_host.mojo, gemm/mx_cells.mojo). Held by the float32 model unit (nnseq), every edit of a format would
rebuild the float32 model table and make its tests stale; held by phase 1's unit (operands), every edit of the neural
stack would rebuild linalg.matmul_fp8's library and make its verify tests stale. Here an edit of a reduced-format file
rebuilds this unit (and unit operands for a phase 1 file), an edit of the fit loop rebuilds this unit beside the float32
units that hold the loop, and no float32 unit imports a reduced-format file. The binary64 form (operand_format='float64')
is a unit beside this one (capi/split/unit_doublesnn.mojo): neither holds the other's step.

This root imports the stack's modules DIRECTLY (never sequence/seam_operand_model.mojo, whose split form calls this unit).
State: none of its own; the device contexts, the resident store and the member store are named shared slots every
image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_OPERANDSNN
from core.seam_ids_operandsnn import SEAM_OPERANDSNN_ENTRY
# the entries of this unit's formats, each column's body imported inside its own compile-time branch there (a CPU
# library parses no device module): the same function sequence/seam_operand_model.mojo's single form names
from sequence.operand_model_entries import operand_model_entry


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_OPERANDSNN_ENTRY:
        # ints[1]: the operand format's word; a word of another unit is refused there, in words
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            operand_model_entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("operandsnn", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_OPERANDSNN, aa, na)
    else:
        # this unit serves no family and no function table (tools/ops/capi_units.json "operandsnn")
        raise split_not_here("operandsnn", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_operandsnn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
