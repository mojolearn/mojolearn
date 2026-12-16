# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL MODEL STACK UNIT of the split C library (cut out of the nnrt unit, 2026-12-15; capi/split/unit_nnrt.mojo
THE FOUR NEURAL STACK UNITS; core/split_unit.mojo): the Sequential / CNN / RNN model table
(sequence/model_host_dispatch.mojo and sequence/model_device_dispatch.mojo `model_native_v1`: its fits instantiate
autograd/model.mojo `model_fit`, the largest generic the old unit held) and a GPU column's x_sequence member device
store, reached by the family units (nnmodels, nnlayer, nnsession) through their COARSE calls only
(core/seam_ids_nnrt.mojo THE RULE): a route's entry, once per route or function plan. It serves no member family and no
function table of its own (tools/ops/capi_units.json "nnseq"). Exports `mjunit_nnseq_v1` only.

This root imports the stack's modules DIRECTLY (never autograd/seam_nnrt_entries.mojo, whose split form calls the stack
units). State: none of its own; the model session store, the resident models and the device contexts are named shared
slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE), so the same values are read here as in the
units that held this code before the cut."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNSEQ
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_MODEL, NNRT_ENTRY_SEQ_MEMBER_STORE


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit on its column: the same names
    autograd/seam_nnrt_entries.mojo's single form returns."""
    # Each column's forms are imported inside its own branch (function-local, as x_cnn/max_conv_arm.mojo names MAX's
    # conv only in the build that uses it), never at module level: a module-level import is parsed and type-checked on
    # every column whether or not the branch that names it is compiled, and on this box that costs about 1-1.8 s per
    # thousand lines (capi/split/unit_nntrain.mojo says what it cost there). The model table's device form reaches 22
    # modules (6k lines) the host form does not.
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from sequence.model_host_dispatch import model_native_v1 as _seq_model_host_v1
        if which == NNRT_ENTRY_SEQ_MODEL:
            return _seq_model_host_v1
        # the member device store: a GPU column only (device_store / sequence_ctx). Named on the host column, the host
        # build would elaborate device kernels (capi/split/unit_nntrain.mojo, the schedule entries, says how that
        # failed); the host column refuses (split_not_here), its rows never ask
    else:
        from sequence.model_device_dispatch import model_native_v1 as _seq_model_device_v1
        # lane w75-seq-rows (2026-12-14): the x_sequence member device store of a GPU column, asked once per MLP /
        # Sequence / CNN route by the nnmodels unit's rows (sequence/member_route_rows_fam2g.mojo `fifth`); the store
        # lives on the shared sequence context, the one model_native_v1 resolves a slot word on
        from sequence.seq_member_store import seq_member_store_v1
        if which == NNRT_ENTRY_SEQ_MODEL:
            return _seq_model_device_v1
        if which == NNRT_ENTRY_SEQ_MEMBER_STORE:
            return seq_member_store_v1
    raise split_not_here("nnseq", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnseq", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNSEQ, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnseq")
        raise split_not_here("nnseq", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnseq_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
