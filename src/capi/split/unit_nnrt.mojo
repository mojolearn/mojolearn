# SPDX-License-Identifier: Apache-2.0
"""THE NEURAL STACK UNIT of the split C library (sub-lane split-stack-nn, round 3 untangle, 2026-12-08;
core/split_unit.mojo): the autograd / training runtime and the sequence, mamba, transformer and x_cnn kernels it
dispatches, reached by the family units (nnmodels, nnsession, nnlayer, nnscvi, lmbyte, lmcausal, series) through
their COARSE calls only (core/seam_ids_nnrt.mojo THE RULE): a route's entry (a kernel table, a function table, a
member entry: once per route or function plan), a whole SCVI fit or inference, a BatchSource opened or moved once per
fit. It serves no member family and no function table of its own (tools/ops/capi_units.json "nnrt"): REFUSAL, ROUTE,
NEW_KIND, WORDS, FN_ROUTE and VERIFY are not asked of it. Exports `mjunit_nnrt_v1` only.

This root imports the stack's modules DIRECTLY (never the seam modules autograd/seam_nnrt_*.mojo: in a split build those
are the overlay forms that call this unit). State: none of its own; the session store, the BatchSource store and the
device contexts are the named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_NNRT
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_MODEL, NNRT_ENTRY_XSEQ_GLUE, NNRT_ENTRY_XCNN, NNRT_ENTRY_MAMBA_STATE,
    NNRT_ENTRY_BYTE_LM_SESSIONS, NNRT_ENTRY_BYTE_LM_TRAINER, NNRT_ENTRY_BYTE_LM_GLUE, NNRT_ENTRY_TRAIN_PRIMITIVE,
    NNRT_ENTRY_OPTIMIZER, NNRT_ENTRY_NN2B_FN, NNRT_ENTRY_NN2B2_IMPORT, NNRT_ENTRY_HF_CATALOG,
    NNRT_ENTRY_SESSION_MEMBER, NNRT_ENTRY_NN1_GRADCHECK, NNRT_ENTRY_NN1_SEAL, NNRT_ENTRY_MODEL_VERIFY,
)
# lane w57-trainer (2026-12-13): the cooperative byte-LM schedule table and its session cell, asked once per
# ParallelByteLanguageModelTrainer construction by the meta unit (training/seam_byte_schedule.mojo's split form); the
# sessions run on training/byte_lm.mojo, which this unit already compiles for byte_lm_native_v1
from core.seam_ids_nnrt import NNRT_ENTRY_BYTE_LM_SCHEDULE, NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL
from training.byte_lm_door_run import byte_lm_schedule_v1, byte_lm_schedule_cell_v1
# lane w58-finish (2026-12-13): the schedule session's destruction, which cannot raise (its own function type and its
# own seam: core/byte_lm_schedule_cell_words.mojo); asked once per trainer construction, called once per trainer free
from core.seam_ids_nnrt import SEAM_NNRT_BYTE_SCHEDULE_RELEASE
from core.byte_lm_schedule_cell_words import ByteScheduleRelease
from training.byte_lm_door_run import byte_lm_schedule_session_release_v1
# lane w75-seq-rows (2026-12-14): the x_sequence member device store of a GPU column, asked once per MLP / Sequence /
# CNN route by the nnmodels unit's rows (sequence/member_route_rows_fam2g.mojo `fifth`); the store lives on this
# unit's shared sequence context, the one its model_native_v1 resolves a slot word on
from core.seam_ids_nnrt import NNRT_ENTRY_SEQ_MEMBER_STORE
from sequence.seq_member_store import seq_member_store_v1
from autograd.model_verify_entry import model_verify_fn_entry_v1
from sequence.model_host_dispatch import model_native_v1 as _seq_model_host_v1
from sequence.model_device_dispatch import model_native_v1 as _seq_model_device_v1
from sequence.xseq_glue_host import x_sequence_glue_host_v1
from sequence.xseq_glue_device import x_sequence_glue_device_v1
from x_cnn.host.entry_runs_host import x_cnn_host_entry_v1
from x_cnn.entry_runs import x_cnn_entry_v1
from mamba.host.native_block_dispatch import mamba_host_state_v1
from mamba.native_state_dispatch import mamba_state_v1
from training.byte_lm_host_session_entry import byte_lm_host_sessions_v1
from training.byte_lm_host_trainer_dispatch import host_trainer_native_v1
from training.byte_lm_host_glue_entry import byte_lm_host_glue_v1
from training.byte_lm_session_entry import byte_lm_sessions_v1
from training.byte_lm_native_dispatch import byte_lm_native_v1
from training.byte_lm_glue_entry import byte_lm_glue_v1
from training.host.native_primitive_dispatch import host_primitive_v1
from training.native_primitive_dispatch import native_primitive_v1
from training.host.optimizer_native import optimizer_host_v1
from training.optimizer_native_gpu import optimizer_gpu_v1
from training.fn_entry_nn2b import nn2b_fn_entry_v1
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


def _address_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (core/split_unit.mojo `_split_locate`'s form)."""
    var held = entry
    var address = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return address


def _release_address_of(entry: ByteScheduleRelease) -> Int:
    """The code address of the schedule session's release entry (`_address_of`'s form at that entry's type)."""
    var held = entry
    var address = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return address


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) on this unit's column: the same names
    autograd/seam_nnrt_entries.mojo's single form returns."""
    if which == NNRT_ENTRY_SEQ_MODEL:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _seq_model_host_v1
        else:
            return _seq_model_device_v1
    if which == NNRT_ENTRY_XSEQ_GLUE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return x_sequence_glue_host_v1
        else:
            return x_sequence_glue_device_v1
    if which == NNRT_ENTRY_XCNN:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return x_cnn_host_entry_v1
        else:
            return x_cnn_entry_v1
    if which == NNRT_ENTRY_MAMBA_STATE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return mamba_host_state_v1
        else:
            return mamba_state_v1
    if which == NNRT_ENTRY_BYTE_LM_SESSIONS:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return byte_lm_host_sessions_v1
        else:
            return byte_lm_sessions_v1
    if which == NNRT_ENTRY_BYTE_LM_TRAINER:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return host_trainer_native_v1
        else:
            return byte_lm_native_v1
    if which == NNRT_ENTRY_BYTE_LM_GLUE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return byte_lm_host_glue_v1
        else:
            return byte_lm_glue_v1
    if which == NNRT_ENTRY_TRAIN_PRIMITIVE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return host_primitive_v1
        else:
            return native_primitive_v1
    if which == NNRT_ENTRY_OPTIMIZER:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return optimizer_host_v1
        else:
            return optimizer_gpu_v1
    if which == NNRT_ENTRY_NN2B_FN:
        return nn2b_fn_entry_v1
    if which == NNRT_ENTRY_NN2B2_IMPORT:
        return nn2b2_import_entry_v1
    if which == NNRT_ENTRY_HF_CATALOG:
        return hf_catalog_verify_v1
    if which == NNRT_ENTRY_SESSION_MEMBER:
        return session_member_v2
    if which == NNRT_ENTRY_NN1_GRADCHECK:
        return nn1_gradcheck_entry_v1
    if which == NNRT_ENTRY_NN1_SEAL:
        return nn1_seal_entry_v1
    if which == NNRT_ENTRY_MODEL_VERIFY:
        return model_verify_fn_entry_v1
    # The cooperative schedule's sessions are GPU byte-LM code (device launches in training/byte_lm_parallel.mojo,
    # byte_lm_offload.mojo and the pools): they are named on a GPU column only, as training/
    # cross_vendor_trainer_member.mojo named `byte_lm_schedule_v1` before lane w57-trainer and still asks for them
    # (`comptime if not MEMBER_ROUTE_COLUMN_HOST`). Named on every column, the host build elaborated the device
    # kernels: box job cpc1-0002 (2026-12-13, Linux CPU, no GPU target), "target 'unknown' is not supported by this
    # build", the unit did not build. The host column refuses (split_not_here); it never asks.
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if which == NNRT_ENTRY_BYTE_LM_SCHEDULE:
            return byte_lm_schedule_v1
        if which == NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL:
            return byte_lm_schedule_cell_v1
        # the member device store: a GPU column only (device_store / sequence_ctx), as the schedule entries
        if which == NNRT_ENTRY_SEQ_MEMBER_STORE:
            return seq_member_store_v1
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
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _address_of(
            _entry(split_int(pp, np, 1)))
    elif seam == SEAM_NNRT_BYTE_SCHEDULE_RELEASE:
        # a GPU column only (the schedule entries in `_entry` above say why)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("nnrt", "seam " + String(seam))
        else:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _release_address_of(
                byte_lm_schedule_session_release_v1)
    else:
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
