# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL SESSION STACK UNIT of the split C library (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; cut
into four units on 2026-12-15; core/split_unit.mojo): the autograd program / session runtime, reached by the family
units (nnsession, nnlayer, nnmodels, nnscvi, lmcausal, evidence) through their COARSE calls only
(core/seam_ids_nnrt.mojo THE RULE): the NnSession member entry, its gradcheck and seal tables, the nn2b2 import table,
the HF catalog verification table and the model_verify table (once per route or function plan), a whole SCVI fit or
inference, and a BatchSource opened or moved once per fit. It serves no member family and no function table of its own
(tools/ops/capi_units.json "nnrt"): REFUSAL, ROUTE, NEW_KIND, WORDS, FN_ROUTE and VERIFY are not asked of it. Exports
`mjunit_nnrt_v1` only.

THE FOUR NEURAL STACK UNITS (2026-12-15). The neural runtime was one unit that took 814-938 s on the 32-core CPU box,
the whole build's wall. It is cut along its entries, by what each entry INSTANTIATES (the instantiation report of the
Apple build 1b16fb26e7: nnrt 16.2 MB of code): this unit (the program runtime's training loops,
`_train_program_control`, and the session's ops), capi/split/unit_nnseq.mojo (the Sequential / CNN / RNN table and its
`model_fit` instances, the largest generic of the old unit), capi/split/unit_nnkern.mojo (the x_cnn, mamba and
x_sequence glue tables) and capi/split/unit_nntrain.mojo (the byte-LM sessions, trainer and schedule, the training
primitives, the optimizers and the nn2b function table). Which unit answers each NNRT_ENTRY_* word is
capi/split/front/autograd/seam_nnrt_entries.mojo's (each getter names its unit); a unit asked for an entry of another
refuses in words (split_not_here).

This root imports the stack's modules DIRECTLY (never the seam modules autograd/seam_nnrt_*.mojo: in a split build those
are the overlay forms that call the stack units). State: none of its own; the session store, the BatchSource store and
the device contexts are the named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNRT
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_NN2B2_IMPORT, NNRT_ENTRY_HF_CATALOG, NNRT_ENTRY_SESSION_MEMBER, NNRT_ENTRY_NN1_GRADCHECK,
    NNRT_ENTRY_NN1_SEAL, NNRT_ENTRY_MODEL_VERIFY,
)
from autograd.model_verify_entry import model_verify_fn_entry_v1
from autograd.import_entry_nn2b2 import nn2b2_import_entry_v1
from autograd.hf_catalog_verify import hf_catalog_verify_v1
from autograd.session_member import session_member_v2, nn1_gradcheck_entry_v1, nn1_seal_entry_v1
from core.cast_in import CastIn
from core.seam_ids_nnrt import SEAM_NNRT_SCVI_FIT, SEAM_NNRT_SCVI_INFER
from core.scvi_types import ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts
from autograd.scvi_run import scvi_fit_run, scvi_infer_run
from core.seam_ids_nnrt import (
    SEAM_NNRT_SOURCE_OPEN, SEAM_NNRT_SOURCE_MOVED, SEAM_NNRT_SOURCE_SPEC, SEAM_NNRT_SOURCE_OPEN_AT,
    SEAM_NNRT_SOURCE_POSITION_OUT,
)
from core.batch_source_spec import BatchSourceSpec
from autograd.session_member import (
    session_batch_source_open, session_batch_source_moved, session_batch_source_spec, session_batch_source_open_at,
    session_batch_source_position_out,
)

comptime _IntListP = MutPointer[List[Int], MutUntrackedOrigin]
comptime _F64ListP = MutPointer[List[Float64], MutUntrackedOrigin]
comptime _CastInP = MutPointer[CastIn, MutUntrackedOrigin]
comptime _CountsP = MutPointer[ScviCounts, MutUntrackedOrigin]


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit: the same names
    autograd/seam_nnrt_entries.mojo's single form returns. The same table on both columns (each chooses its column
    inside)."""
    if which == NNRT_ENTRY_SESSION_MEMBER:
        return session_member_v2
    if which == NNRT_ENTRY_NN1_GRADCHECK:
        return nn1_gradcheck_entry_v1
    if which == NNRT_ENTRY_NN1_SEAL:
        return nn1_seal_entry_v1
    if which == NNRT_ENTRY_NN2B2_IMPORT:
        return nn2b2_import_entry_v1
    if which == NNRT_ENTRY_HF_CATALOG:
        return hf_catalog_verify_v1
    if which == NNRT_ENTRY_MODEL_VERIFY:
        return model_verify_fn_entry_v1
    # the other entries are the nnseq, nnkern and nntrain units' (capi/split/front/autograd/seam_nnrt_entries.mojo)
    raise split_not_here("nnrt", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the whole runs (SCVI fit / inference, a BatchSource fit's opens and moves) before the
    # entry tables (once per table per process: the front keeps them, SplitNnrtEntries)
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
    elif seam == SEAM_NNRT_SOURCE_OPEN:
        # addresses: what (String), the caller's slot address, its kept source address; ints: handle
        var held = session_batch_source_open(split_int(pp, np, 1),
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = held[0]
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = held[1]
    elif seam == SEAM_NNRT_SOURCE_MOVED:
        session_batch_source_moved(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_NNRT_SOURCE_SPEC:
        # addresses: what (String), the caller's BatchSourceSpec; ints: handle
        MutPointer[BatchSourceSpec, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = (
            session_batch_source_spec(split_int(pp, np, 1),
                MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[]))
    elif seam == SEAM_NNRT_SOURCE_OPEN_AT:
        # addresses: what (String), the caller's source address; ints: handle, epoch, consumed
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = session_batch_source_open_at(
            split_int(pp, np, 1), MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[],
            split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_NNRT_SOURCE_POSITION_OUT:
        session_batch_source_position_out(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        # SEAM_NNRT_BYTE_SCHEDULE_RELEASE is the nntrain unit's (capi/split/unit_nntrain.mojo)
        raise split_not_here("nnrt", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNRT, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnrt")
        raise split_not_here("nnrt", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnrt_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
