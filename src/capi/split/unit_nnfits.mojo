# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL FITS STACK UNIT of the split C library (lane w981, 2026-12-28: cut out of the nnseq unit, whose host
compile took 395 s; capi/split/unit_nnseq.mojo CUT ON 2026-12-28; core/split_unit.mojo): the sequence model table's
FITS GROUP (sequence/model_host_dispatch.mojo and sequence/model_device_dispatch.mojo
`model_native_v1[MODEL_TABLE_FITS]`: the MLP and RNN fits and predicts, the consumed outputs, the CNN classifier's
fit, resident open and predict and the close of its session), reached by the nnmodels unit's MLP, Sequence and CNN
rows (sequence/member_route_rows_fam2g.mojo) through their COARSE call only (core/seam_ids_nnrt.mojo THE RULE): the
route's entry, once per route. It serves no member family and no function table of its own (tools/ops/capi_units.json
"nnfits"). Exports `mjunit_nnfits_v1` only.

WHAT A CALL PAYS. Nothing new: the route asks for this entry once, as it asked for the one table; a member's fit or
predict is the indirect call through its EntryRef it was, with fewer compares before its operation.

This root imports the stack's modules DIRECTLY (never autograd/seam_nnrt_entries.mojo, whose split form calls the stack
units). State (Care, a second binary): none of its own. The entry was compiled into the nnseq unit and is compiled
into this one instead, once per column as before; what its operations read (the member device store, the resident
blocks, the CNN sessions' registry, the device contexts) are named shared slots every image reads
(core/split_unit.mojo ONE PROCESS-WIDE STATE): the store the nnseq unit hands to the same rows is the one this entry
resolves a slot word on, as the operandsnn unit's entries already do from another library."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNFITS
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_FITS
from sequence.neural_model_ops import MODEL_TABLE_FITS


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit on its column: the same name
    autograd/seam_nnrt_entries.mojo's single form returns."""
    # Each column's form is imported inside its own branch, never at module level (capi/split/unit_nnseq.mojo says why)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.model_host_dispatch import model_native_v1 as _seq_model_host_v1
        if which == NNRT_ENTRY_SEQ_FITS:
            return _seq_model_host_v1[MODEL_TABLE_FITS]
    else:
        from sequence.model_device_dispatch import model_native_v1 as _seq_model_device_v1
        if which == NNRT_ENTRY_SEQ_FITS:
            return _seq_model_device_v1[MODEL_TABLE_FITS]
    raise split_not_here("nnfits", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnfits", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNFITS, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnfits")
        raise split_not_here("nnfits", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnfits_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
