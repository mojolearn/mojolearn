# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BINARY64 MODEL UNIT of the split C library (unit `doublesnn`; lane w972, 2026-12-27; core/split_unit.mojo;
docs/plans/OPEN_WORK_0.9.2.md section E1c): the model table that serves the multi-layer perceptron's fit and predict
with operand_format='float64' (sequence/f64_model_entries.mojo `f64_model_native_v1[word]`: the family's one fit loop,
sequence/mlp_fit.mojo `mlp_fit_step`, with sequence/mlp_f64_step.mojo `MLPStepF64`), reached by the nnmodels unit's member
through its one COARSE call (core/seam_ids_operandsnn.mojo SEAM_DOUBLESNN_ENTRY: the table's entry, once a fit or predict
call of a model built with that operand format). WHICH FORMATS: the rows of core/operand_formats.mojo whose unit is the
binary64 one; this root names none. It serves no member family and no function table of its own
(tools/ops/capi_units.json "doublesnn"). Exports `mjunit_doublesnn_v1` only.

WHY A UNIT OF ITS OWN (capi/split/unit_operandsnn.mojo's reason, a third time). Its closure is the neural stack's fit loop
and executor, the binary64 form (sequence/mlp_f64_step.mojo, sequence/mlp_d64_ops.mojo), the binary64 product
(gemm/f64_cells.mojo, gemm/f64_device.mojo, gemm/host/f64_host.mojo) and the float64 words with their software arithmetic
(core/d64_words.mojo, core/soft_f64.mojo, core/special_d64.mojo, core/tails64.mojo). Held by the reduced formats' unit
(operandsnn), every edit of the software doubles would rebuild the six reduced formats and make their verify tests
stale, and every edit of a reduced cell would rebuild this form; held by linalg.matmul_fp64's unit (doubles), every edit
of the neural stack would rebuild that function's library. Here an edit of the binary64 form or of the software doubles
rebuilds this unit (and unit doubles for the product's files or the doubles), an edit of the fit loop rebuilds this unit
beside the others that hold the loop, and no float32 unit and no reduced-format unit imports a file of this form.

This root imports the stack's modules DIRECTLY (never sequence/seam_operand_model.mojo, whose split form calls this unit).
State: none of its own; the device contexts, the resident store and the member store are named shared slots every
image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_DOUBLESNN
from core.seam_ids_operandsnn import SEAM_DOUBLESNN_ENTRY
# the entry of this unit's format, each column's body imported inside its own compile-time branch there: the same
# function sequence/seam_operand_model.mojo's single form names
from sequence.f64_model_entries import f64_model_entry


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_DOUBLESNN_ENTRY:
        # ints[1]: the operand format's word; a word of another unit is refused there, in words
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            f64_model_entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("doublesnn", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_DOUBLESNN, aa, na)
    else:
        # this unit serves no family and no function table (tools/ops/capi_units.json "doublesnn")
        raise split_not_here("doublesnn", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_doublesnn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
