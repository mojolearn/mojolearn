# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCVI RUN STACK UNIT of the split C library (lane w981, 2026-12-28: cut out of the nnrt unit, whose host compile
took 407 s; capi/split/unit_nnrt.mojo CUT AGAIN ON 2026-12-28; core/split_unit.mojo): a whole SCVI fit and a whole
SCVI inference over every cell (autograd/scvi_run.mojo over autograd/scvi_model.mojo), asked by the nnscvi unit's
member through autograd/seam_nnrt_scvi.mojo: once per fit, once per inference call. It serves no member family, no
function table and no entry word (tools/ops/capi_units.json "nnscvirun"). Exports `mjunit_nnscvirun_v1` only.

WHY A UNIT. The two runs instantiate SCVI's model on the tape; no session entry and no import table reads it, so an
edit of SCVI rebuilds this library and the nnscvi member's, and no session or import code.

WHAT A CALL PAYS. Nothing new: the same seam, crossed once per fit or inference call, of this unit and not nnrt.

This root imports the stack's modules DIRECTLY. State (Care, a second binary): none of its own; the runs were compiled
into the nnrt unit and are compiled into this one instead, and write their answers into the caller's values."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_NNSCVIRUN
from core.cast_in import CastIn
from core.seam_ids_nnrt import SEAM_NNRT_SCVI_FIT, SEAM_NNRT_SCVI_INFER
from core.scvi_types import ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts
from autograd.scvi_run import scvi_fit_run, scvi_infer_run

comptime _IntListP = MutPointer[List[Int], MutUntrackedOrigin]
comptime _F64ListP = MutPointer[List[Float64], MutUntrackedOrigin]
comptime _CastInP = MutPointer[CastIn, MutUntrackedOrigin]
comptime _CountsP = MutPointer[ScviCounts, MutUntrackedOrigin]


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The nnrt root's statements for the two seams."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_SCVI_FIT:
        # addresses: cfg ints, cfg floats, fit options, counts, batch codes, labels, the caller's ScviFitResult;
        # ints: warm address, warm count, curve, validation curve (autograd/seam_nnrt_scvi.mojo split form)
        MutPointer[ScviFitResult, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 6))[] = scvi_fit_run(
            _IntListP(unsafe_from_address=split_int(aa, na, 0))[],
            _F64ListP(unsafe_from_address=split_int(aa, na, 1))[],
            MutPointer[ScviFitOptions, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[],
            _CountsP(unsafe_from_address=split_int(aa, na, 3))[],
            _CastInP(unsafe_from_address=split_int(aa, na, 4))[],
            _CastInP(unsafe_from_address=split_int(aa, na, 5))[],
            split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4))
    elif seam == SEAM_NNRT_SCVI_INFER:
        # addresses: config, inference options, counts, batch codes, labels; ints: params address, dst address
        scvi_infer_run(
            MutPointer[ScviConfig, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[],
            MutPointer[ScviInferOptions, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[],
            _CountsP(unsafe_from_address=split_int(aa, na, 2))[],
            _CastInP(unsafe_from_address=split_int(aa, na, 3))[],
            _CastInP(unsafe_from_address=split_int(aa, na, 4))[],
            split_int(pp, np, 1), split_int(pp, np, 2))
    else:
        raise split_not_here("nnscvirun", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNSCVIRUN, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnscvirun")
        raise split_not_here("nnscvirun", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnscvirun_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
