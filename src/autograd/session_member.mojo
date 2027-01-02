# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL SESSION AS A MEMBER: family 62 NN_SESSION (lane NN1, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md
sections 1, 3, 4.1, 5, 6, 8, 10, 12; the schema core/schema/nn_session.json; the route row
core/member_route_rows_nn1.mojo). One entry, `session_member_v2`, named directly by the C library's route row.

KINDS: 0 ops.Session, 1 ops.BatchSource, 2 ImportedProgram, 3 GraphIR, 4 ops.Program (a Program is a state of its
own, holding its session: NN_SURFACE 3.3 lists "a Program its session" among the held states; its Python methods
are its own, as `p.run(X)`, so the C form keeps that shape: AGENTS.md "Parameters are what people expect"). The
kind is NEW word 0 (core/schema/nn_session.json "words").

THE CALLS. Every method is MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY and `call.block` = the method's query (the
door's frontend code, autograd/autograd_ops_frontend_run.mojo `_SOP_*`, for a Session method; SESSION_Q_* below and in
autograd/session_parts.mojo for BatchSource and Program methods); its values arrive as the reader's FINALS (`call.values`, grammar C59), its arrays
as the C caller's array block (`call.arrays` ..., C54), its outputs go to the dst block, the RESULT list and
`call.value` (C55; autograd/session_op_admit.mojo `SessionSink`). A "state" output (`capture`, `load_program`,
`load_training`) writes its member handle and kind to `call.out_state` / `call.out_state_kind`: the C library wraps it
into a state of this family and holds the calling session for it (C53 keep; WIRING in the lane's RESULT).

THE PARTS (audit w981a, 2026-12-28). This file holds a Session's own operations, the BatchSource and GraphIR methods,
NEW, FREE and EXPORT. A Program's methods, its fits and the owned programs are parts of their own, each an entry the
state's route holds (`route.second`, `third`, `fourth`, resolved once per construction): autograd/session_parts.mojo.

ONE BODY. Every method runs the session entry the Python door runs (autograd/ops_api.mojo `OpsSession`, the program
entries of autograd/program_entries.mojo, autograd/program_control.mojo, autograd/program_control_grad.mojo, the
checkpoints of autograd/model_checkpoint.mojo, autograd/program_training_checkpoint.mojo, autograd/control_checkpoint.mojo,
autograd/program_save.mojo, the batch source of autograd/batch_source.mojo); the door's UNPACK and PACK are moved here
over typed values (their file:line beside each branch). Bits: the same kernels in the same order as the Python door:
a C call and a Python call of one operation give the same bits on one column; nothing here changes a kernel.

THE STATE STORE: a process-wide store of fixed chunks (the seqmc/seqmc_member.mojo form), one slot by name. A
Session slot holds the session's id and its `OpsSession` ADDRESS, resolved once at NEW (no session-table lookup per
call: the door's `ops_session` takes the store lock and scans the open sessions on every operation), and the three
SCRATCH lists of the eager operations (cleared per call, capacity kept). A Program slot holds its session's member
handle and its program id; a BatchSource slot its typed words (`BatchSourceSpec`) and the opened source kept across
fits (the Python handle's `_owner`).

THE COLUMN: one library per column (core/member_route_rule.mojo MEMBER_ROUTE_COLUMN_HOST): the CPU library runs the
sessions on `HostExec` (executor kind OPS_HOST), a GPU library on `DeviceExec` (OPS_DEVICE), the same pairs the Python
images open. Only the column's pair is instantiated (`comptime if`): the CPU library compiles no device call.

SECOND BINARY: the sessions live in autograd/ops_api.mojo's process-wide store (`MojolearnAutogradOpsSessions*V2`,
shared by name with a Python image loaded in the same process); a C session is reached only through this member's
store (the C ABI has no way to name a Python session id), so neither binary ever closes the other's session. This
store (`MojolearnNnSessionMemberStoreV6`) is reached only from the C library.

THE GIL / THREADS: MEMBER_GIL_DOOR: the session is not thread-safe (as in Python): the C library serializes calls
under its process-wide adapter lock (capi/mojolearn_core.h THREADS).

SERIAL BY NATURE: the store's bookkeeping and one call's admission; the operations are the session's.
"""
from std.sys.info import size_of
from std.memory import bitcast
from core.abi.abi_core import (
    MemberCall, member_call_from_spans, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_CAN_PREDICT, MEMBER_GIL_DOOR, MEMBER_FAMILY_QUERY, member_unsupported, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_FAMILY, MemberMatrix, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I64, MEMBER_DTYPE_MASK, MEMBER_U8, MEMBER_F64, MEMBER_I32
# lane w776: a source's position saved and restored; every other holder of device words refused in words
from core.member_walk import walk_take_f64, walk_take_i64, walk_view_f64
from core.process_lock import process_lock_at, process_lock_depth  # lane w1098a: how deeply programs' loads nest
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_NEW_BLANK, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_part_refused,
    saved_row_i64, saved_row_u8, saved_take_u8, saved_damaged,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.refusal_fields import refusal_field
from core.seed_u64 import seed_u64_parse, SEED_TEXT_OK  # lane nf-pa: BatchSource state words of 2**63 or more
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.cluster_member_words import member_words_take_text
from core.result_store import ResultArray
from core.result_store import ResultNesting  # lane core-state (row 13): the dotted RESULT's nesting, from core
from core.cast_in import CastIn
from core.native_json_value import (
    JsonDoc, json_add_null, json_add_bool, json_add_int, json_add_float, json_add_string, json_add_array,
    json_add_object, json_push, json_put, json_parse, json_member, json_kind, json_count, json_item,
    json_string, json_truthy, json_number_int, JSON_NULL, JSON_STRING, JSON_ARRAY, JSON_OBJECT, JSON_NUMBER,
)
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from autograd.ops_api import OpsSession, ops_session_close, ops_session, OPS_HOST, OPS_DEVICE
from autograd.session_second import session_hvp_bound  # lane w1401: hvp through a function of the library
from autograd.session_second import session_jvp_rules  # lane w1418: jvp through one
from autograd.program import OpsProgram
# lane w877: a public function as a node of the session (s.fft.rfft(x), function_value, function_report)
from autograd.function_node import (
    OPS_FUNCTION, FN_IN_FIELD, FN_IN_TENSOR, FN_OUT_ALIAS, FN_OUT_UPLOAD, FN_OUT_CAST, FN_OUT_FIELD,
)
from core.fn_entry_kit import field_text  # lane w885: the names of a function's answer
from autograd.function_bind import FnBlock  # lane w897: the arrays of a call in a session
# lane w907: an estimator's call made ready for the binder (`_estimator_asked`)
from autograd.function_args import FN_ARRAY_MARK, FN_INPUT_MARK, FN_STATE_MARK, FN_TABLE_MARK, FN_VALUE_MARK
from autograd.function_bind import (
    COMPOSED_NOT, COMPOSED_UNASKED, COMPOSED_YES, FnSignature, PATH_FUNCTION, PATH_CLASS, PATH_MEMBER, fn_tree,
    fn_named_values, fn_of_estimator, fn_member_signature,
)
# lane w927: a TREE's nodes, from the one module that states them (autograd/function_tree.mojo), under the short names the
# bodies below use; nothing private of autograd/function_bind.mojo is imported here
from autograd.function_tree import ARG_BY_PLACE as _BY_PLACE
from autograd.function_tree import ARG_TREE as _VALUE_TREE
from autograd.function_tree import ARG_TREE_LIST as _TREE_LIST
from autograd.function_tree import ARG_TREE_DICT as _TREE_DICT
from autograd.function_tree import ARG_TREE_TENSOR as _TREE_TENSOR
from autograd.function_tree import arg_text_cut as _cut
from autograd.function_tree import arg_tree_kind as _kind
from autograd.function_tree import arg_tree_count as _count
from autograd.function_tree import arg_tree_listed as _listed
from autograd.function_tree import arg_tree_next as _next
from autograd.function_tree import arg_tree_items as _items
from autograd.function_tree import arg_tree_member as _member
from autograd.function_tree import arg_tree_root as _root
from autograd.function_tree import arg_tree_named as _named
from autograd.function_tree import arg_tree_copied as _copied
from autograd.member_compose import member_composed, member_compose_serves  # lane w1106, audit w1106a
from autograd.member_compose_explained import explained_class, explained_composed, explained_made  # lane w1249
from autograd.member_compose_folds import folds_composed, folds_function  # lane w1249
from autograd.member_node import MEMBER_FEATURE_NAMES, MEMBER_NEW, MEMBER_TEXTS_OUTPUT, member_state_refusal
from core.result_store import result_at
from core.verify_c import verify_c_member_signature
from autograd.autograd_ops_frontend_run import _SOP_FUNCTION, _SOP_FUNCTION_VALUE, _SOP_FUNCTION_REPORT
from core.result_store import result_notices_append  # lane w877: a function node's warnings on Session.function's answer
from autograd.program_io import ProgramInput
from autograd.program_training_checkpoint import program_training_load
from autograd.control_checkpoint import control_load
from autograd.session_weights_load import session_weights_checkpoint, session_weights_named_arrays
from autograd.import_reader import onnx_close
from autograd.session_graph import graph_data_range
from autograd.model_checkpoint import (
    ops_save_state, ops_load_state, ops_load_program, ops_load_program_bytes, ops_program_bytes,
)
from autograd.program_states import program_carried
from autograd.gradient_diagnostics import gradient_report, ValueSummary
from autograd.profile import ag_profile_report, ag_profile_reset
from autograd.session_input_run import session_input_tensor
from autograd.optimizer_requests import OpsOptimizerRequest, OpsOptimizerExtras, OpsOptimizerRestoreRequest, ops_optimizer_codes
from autograd.nn_scan_frontend import session_scan
from autograd.nn_ckpt_frontend import session_checkpoint
from autograd.nn_gradcheck import GradcheckResult, gradcheck_inputs
from autograd.ops_block_frontend import (
    SESSION_ATTENTION_MIN_PIECES, SESSION_ATTENTION_GATE, session_mamba_code, session_attention_ints,
    session_attention_option_words, session_block_create, session_block_step, session_lm_rows, session_lm_pick,
    session_lm_alive, session_rnn, session_rnn_state, session_projected_lstm,
)
from autograd.block_step_ops import OPS_ATTN_STEP
from transformer.rope_scaling_words import (
    RopeScaling, rope_scaling_dict, rope_scaling_number, rope_scaling_stretched, rope_scaling_type, rope_scaling_whole,
)
from autograd.batch_source import (
    BatchSource, BATCH_SOURCE_FORMAT, BS_FIELD_TARGETS, batch_source_open, batch_source_field,
    batch_source_field_name, batch_source_seal, ProgramTrainingSource, program_training_source_refuse,
    batch_source_part_of,
)
from core.batch_source_spec import BatchSourceSpec  # the defining module (lane untangle-nn moved it out of batch_source)
from sequence.ops import CELL_LSTM, CELL_GRU, CELL_RNN_TANH
from autograd.autograd_ops_frontend_run import (
    _append, _SOP_CLOSE, _SOP_RESET, _SOP_FREE, _SOP_GRADIENT_REPORT, _SOP_EXECUTION_PROFILE_BEGIN,
    _SOP_EXECUTION_PROFILE_END, _SOP_PROFILE_RESET, _SOP_PROFILE_REPORT, _SOP_TENSOR, _SOP_IDS, _SOP_STATE,
    _SOP_SHAPE, _SOP_NUMPY, _SOP_GRAD, _SOP_SCALAR, _SOP_BACKWARD, _SOP_GRAD_TENSOR, _SOP_VJP, _SOP_HVP, _SOP_JVP,
    _SOP_CAPTURE, _SOP_PROGRAM_RUN, _SOP_SCAN, _SOP_CHECKPOINT, _SOP_LOAD_PROGRAM, _SOP_SAVE_STATE, _SOP_LOAD_STATE,
    _SOP_LOAD_TRAINING, _SOP_ZERO_GRAD, _SOP_OPTIMIZER, _SOP_STEP, _SOP_SCHEDULER_STEP, _SOP_LEARNING_RATE,
    _SOP_OPTIMIZER_STATE, _SOP_LOAD_OPTIMIZER_STATE, _SOP_PG_LEARNING_RATES, _SOP_MAMBA_BLOCK, _SOP_ATTENTION_BLOCK,
    _SOP_MAMBA_STEP, _SOP_ATTENTION_STEP, _SOP_LSTM, _SOP_GRU, _SOP_RNN, _SOP_LM_ROWS, _SOP_LM_PICK, _SOP_LM_ALIVE,
    _SOP_CUSTOM_OP, _SOP_CUSTOM, _SOP_EMBEDDING, _SOP_TAKE, _SOP_GRADCHECK, _SOP_LOAD_CONTROL, _SOP_LOAD_WEIGHTS,
    _SOP_PG_OPTIMIZER, _SOP_PG_STATE_DICT, _SOP_PG_LOAD_STATE_DICT,
)
from autograd.autograd_ops_frontend_run import _SOP_UPLOAD  # lane doors-device (P13)
from autograd.autograd_ops_frontend_run import _SOP_TO  # lane w1456: the cast to and from float64
from autograd.session_op_admit import SessionArgs, SessionArrays, SessionSink, session_eager, session_h
from autograd.session_op_admit import session_embedding_options, session_take_flat  # lane w642 (N4, N5)
# lane P1c2: DistributedProgram (kind 5) / PartitionedProgram (kind 6), and (rt4r2-rest) the program states' by-name
# export blocks (graph words, parameters): their numbers and views, no driver (autograd/session_owned_member.mojo's)
from autograd.program_export_views import (
    OWNED_KIND_DISTRIBUTED, OWNED_KIND_PARTITIONED, OWNED_Q_DISTRIBUTE, OWNED_Q_PARTITION, OWNED_Q_LOAD_DISTRIBUTED,
    OWNED_Q_LOAD_PARTITIONED, owned_class_name, program_export_serves, program_graph_block, program_graph_view,
    program_tensor_shape, program_tensor_view, PROGRAM_BLOCK_TENSORS,
)
from core.abi.abi_core import MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_SCALARS
# audit w981a: what the member's parts share, and the call of a part through the route's held entries
from autograd.session_parts import (
    SESSION_Q_PROGRAM_FIT, SESSION_Q_PROGRAM_FIT_IF, SESSION_OWNED_EXPORT, SESSION_OWNED_CLOSE, session_part_call,
    session_call_query, session_call_arrays, session_call_sink, session_call_answer, _open_session, _session_ptr,
    _program_of_handle, _source_of_handle, _need_sealed, _source_drop, _source_open, _program_inputs, _shape_field,
    _json_text, _execution_profile_json, _owner_slot, _sized_alone, vmap_made_free,
)
# lane nn2b2: the parameter-group operations (param_group_optimizer, optimizer_state_dict, load_optimizer_state_dict)
from autograd.nn_pg import pg_admit_key
from sequence.ops import OPT_SGD, OPT_LION, OPT_RMSPROP, OPT_ADAGRAD
from training.param_group_spec import ParamGroupSpec, param_group_read
from core.member_schema_types import (
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST,
)

# the family number and the function tables' words: moved unchanged to the leaf autograd/session_words.mojo (sub-lane
# split-stack-nn: a route row names them without compiling this runtime)
from autograd.session_words import (
    NN1_GRADCHECK_ABI, NN1_GRADCHECK_OPERATION_COUNT, NN1_GRADCHECK_OP_GRADCHECK,
    NN1_GRADCHECK_ADDRESSES, NN1_GRADCHECK_INTS, NN1_GRADCHECK_FLOATS, NN1_SEAL_ABI, NN1_SEAL_OPERATION_COUNT,
    NN1_SEAL_OP_SEAL, SESSION_KIND_SESSION, SESSION_KIND_IMPORTED, SESSION_KIND_GRAPH, SESSION_KIND_PROGRAM,
)
# the BatchSource kind word is the leaf hook's (one constant; lane wire-core2)
from autograd.batch_source_schema import SESSION_KIND_BATCH_SOURCE
# the state store (slots, the shared-slot store, mint and lookup): moved unchanged to the leaf autograd/session_store.mojo
# (sub-lane split-stack-nn: a layer that reads a session tensor resolves the handle without compiling this member)
from autograd.session_store import (
    SessionSlot, _STORE, _SlotPtr,
)

# The queries of the BatchSource methods (core/schema/nn_session.json), clear of the door's _SOP_* codes (1 .. 1439):
# one number per Python method. (The Program methods': autograd/session_parts.mojo)
comptime SESSION_Q_SOURCE_STATE_DICT = 2100
comptime SESSION_Q_SOURCE_LOAD_STATE_DICT = 2101
comptime SESSION_Q_SOURCE_NEXT_RECORDS = 2102
comptime SESSION_Q_SOURCE_SEAL = 2103
# lane nn1b: GraphIR's one method (the C form of a TensorInfo's `data`: autograd/session_graph.mojo)
comptime SESSION_Q_GRAPH_DATA_BYTES = 2200

# lane nn1b: the attribute EXPORT blocks (MEMBER_BLOCK_FAMILY + k; core/schema/nn_session.json "block": "FAMILY+k"):
# GraphIR's opset, inputs, outputs, nodes, initializers, source; BatchSource's n_records, n_batches; Program's
# loss_curve_, n_iter_ (Python sets both at fit and has neither before)
comptime SESSION_BLOCK_GRAPH_OPSET = MEMBER_BLOCK_FAMILY + 0
comptime SESSION_BLOCK_GRAPH_TEXT_FIRST = MEMBER_BLOCK_FAMILY + 1  # + 0 inputs .. + 4 source
comptime SESSION_BLOCK_GRAPH_TEXT_LAST = MEMBER_BLOCK_FAMILY + 5
comptime SESSION_BLOCK_SOURCE_N_RECORDS = MEMBER_BLOCK_FAMILY + 10
comptime SESSION_BLOCK_SOURCE_N_BATCHES = MEMBER_BLOCK_FAMILY + 11
# lane parity-nn: BatchSource's n_features, max_length, target_width, sealed (Python's attributes, ops.py:4462-4467)
comptime SESSION_BLOCK_SOURCE_N_FEATURES = MEMBER_BLOCK_FAMILY + 12
comptime SESSION_BLOCK_SOURCE_MAX_LENGTH = MEMBER_BLOCK_FAMILY + 13
comptime SESSION_BLOCK_SOURCE_TARGET_WIDTH = MEMBER_BLOCK_FAMILY + 14
comptime SESSION_BLOCK_SOURCE_SEALED = MEMBER_BLOCK_FAMILY + 15
comptime SESSION_BLOCK_PROGRAM_LOSS_CURVE = MEMBER_BLOCK_FAMILY + 20
comptime SESSION_BLOCK_PROGRAM_N_ITER = MEMBER_BLOCK_FAMILY + 21

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F64P = Pointer[Float64, MutUntrackedOrigin]
comptime _I64P = Pointer[Int64, MutUntrackedOrigin]
comptime _IP = Pointer[Int, MutUntrackedOrigin]


# (SessionSlot, _STORE (core/member_store.mojo's MemberStore: mint / lookup / release), _SlotPtr:
# autograd/session_store.mojo, imported at the top)


def _class_name(kind: Int) -> String:
    if kind == SESSION_KIND_SESSION:
        return "Session"
    if kind == SESSION_KIND_BATCH_SOURCE:
        return "BatchSource"
    if kind == SESSION_KIND_IMPORTED:
        return "ImportedProgram"
    if kind == SESSION_KIND_GRAPH:
        return "GraphIR"
    if kind == OWNED_KIND_DISTRIBUTED or kind == OWNED_KIND_PARTITIONED:
        return owned_class_name(kind)
    return "Program"


# ---------------------------------------------------------------- helpers


def _download_into[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], h: Int, gradient: Bool, sink: SessionSink,
) raises:
    """`numpy(h)` / `grad(h)` (ops door:914): into the caller's dst 0 when it gave one (float32, the tensor's
    element count: one download, no copy, as the door's uninitialized ndarray), else a RESULT field `array`."""
    var sh = s.shape_nd(h)
    # an ids tensor (Session.ids, Session.state(ids=True)) holds int32 words: its values are those words, answered as
    # an int32 field, never written into a float32 dst nor tagged float32 (w31-pa, box run 0098, parity_a program row
    # 3: the int32 word 4 read back as the float32 of its bits, 0). One flag read
    var ids = not gradient and s.holds_ids(h)
    var at = sink.dst(0)
    if s.wide_live > 0 and s.holds_wide(h):
        # lane w1456: a float64 tensor's values, and its gradient's, are float64 numbers: the tensor's words as they lie
        # (two a number) are the array's bytes, in the array's own shape: into the caller's dst when it is a float64
        # one, else a RESULT field, as an ids tensor's. One Int compare a read-back of every other session
        if at != 0 and (sink.dst_dtype(0) & MEMBER_DTYPE_MASK) == MEMBER_F64:
            if gradient:
                s.gradient_into(h, FP(unsafe_from_address=at))
            else:
                s.download(h, FP(unsafe_from_address=at))
            return
        var wide_data = List[UInt8](length=4 * sh.count(), fill=0)
        if gradient:
            s.gradient_into(h, FP(unsafe_from_address=Int(wide_data.unsafe_ptr())))
        else:
            s.download(h, FP(unsafe_from_address=Int(wide_data.unsafe_ptr())))
        sink.put_field(_shape_field("array", s.array_shape(h), wide_data^, MEMBER_F64))
        return
    if at != 0 and not ids and (sink.dst_dtype(0) & MEMBER_DTYPE_MASK) == MEMBER_F32:
        if gradient:
            s.gradient_into(h, FP(unsafe_from_address=at))
        else:
            s.download(h, FP(unsafe_from_address=at))
        return
    var data = List[UInt8](length=4 * sh.count(), fill=0)
    if gradient:
        s.gradient_into(h, FP(unsafe_from_address=Int(data.unsafe_ptr())))
    else:
        s.download(h, FP(unsafe_from_address=Int(data.unsafe_ptr())))  # the tensor's 4-byte words as stored
    sink.put_field(_shape_field("array", sh, data^, MEMBER_I32 if ids else MEMBER_F32))


def _summary(mut doc: JsonDoc, v: ValueSummary) -> Int:
    """bindings/autograd_gradient_diagnostics_pyapi_pack.mojo `_summary_dict`."""
    var d = json_add_object(doc)
    json_put(doc, d, "has_nan", json_add_bool(doc, v.has_nan))
    json_put(doc, d, "has_infinity", json_add_bool(doc, v.has_infinity))
    json_put(doc, d, "has_zero", json_add_bool(doc, v.has_zero))
    json_put(doc, d, "all_zero", json_add_bool(doc, v.all_zero))
    json_put(doc, d, "squared_l2_float32", json_add_float(doc, Float64(v.squared_l2_float32)))
    return d


def _optimizer_request(a: SessionArgs) raises -> Tuple[OpsOptimizerRequest, OpsOptimizerExtras]:
    """`ops_optimizer_unpack` (bindings/nn_pg_pyapi_door.mojo): Session.optimizer's (kind, lr, momentum, nesterov,
    beta1, beta2, eps, weight_decay, schedule, step_size, gamma, alpha, centered, lr_decay,
    initial_accumulator_value, clip_grad_norm, clip_grad_value)."""
    var codes = ops_optimizer_codes(a.word(0), a.word(8))
    var request = OpsOptimizerRequest(codes[0], a.truthy(3), codes[1], a.integer(9, "step_size", 1),
        a.f32(1, "lr"), a.f32(2, "momentum"), a.f32(4, "beta1"), a.f32(5, "beta2"), a.f32(6, "eps"),
        a.f32(7, "weight_decay"), a.f32(10, "gamma"), Float32(0))
    var clip_norm = Float32(0)
    var clip_value = Float32(0)
    if not a.nil(15):
        clip_norm = a.f32(15, "clip_grad_norm")
        if not (clip_norm > Float32(0)):
            raise Error("ValueError: clip_grad_norm must be positive")
    if not a.nil(16):
        clip_value = a.f32(16, "clip_grad_value")
        if not (clip_value > Float32(0)):
            raise Error("ValueError: clip_grad_value must be positive")
    var extras = OpsOptimizerExtras(a.f32(11, "alpha"), a.truthy(12), a.f32(13, "lr_decay"),
        a.f32(14, "initial_accumulator_value"), clip_norm, clip_value)
    return (request, extras)


# ---------------------------------------------------------------- the parameter-group operations (lane nn2b2)
# bindings/nn_pg_pyapi_door.mojo `pg_session_call_py` in core: param_groups is a list of nn.ParamGroup spec values
# (family 66 kind 10: the dict of one group, its keys and values the state's record, training/optim_member.mojo
# `param_group_read`), read ONCE at construction; the state dict is torch's layout flattened into dotted RESULT fields
# (the manifest's "python_result": "flat_dict" rebuilds the dict), and its load takes the same leaves as a DICT of
# numbers (every leaf of that dict is a number: tensor ids, steps, powers, options). Once per call: no loop over
# elements, every loop over groups or a group's parameters.


comptime _VP_SESSION = MutPointer[SchemaValue, MutUntrackedOrigin]


def _pg_put_i64(mut sink: SessionSink, name: String, v: Int) raises:
    var words: List[Int64] = [Int64(v)]
    sink.put_int64s(name, words, 0)


def _pg_put_bool(mut sink: SessionSink, name: String, v: Bool) raises:
    var data = List[UInt8](length=1, fill=UInt8(1) if v else UInt8(0))
    sink.put_field(ResultArray(name.copy(), 4, 0, 1, 0, data^))  # MEMBER_U8


def _pg_put_f64s(mut sink: SessionSink, name: String, values: List[Float64]) raises:
    var data = List[UInt8](length=8 * len(values), fill=0)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(a pair)
        dst[unsafe_offset=k] = values[k]
    sink.put_field(ResultArray(name.copy(), 1, 1, len(values), 0, data^))  # MEMBER_F64


def _pg_number(v: SchemaValue, name: String) raises -> Float32:
    """The door's `_pg_float`: a real scalar (a bool is refused as Python's `program_numeric_scalar` refuses it)."""
    if v.kind != SCHEMA_VALUE_INT and v.kind != SCHEMA_VALUE_FLOAT:
        raise Error("TypeError: " + name + " must be a native real scalar without conversion hooks")
    return Float32(v.number)


def _pg_flag(v: SchemaValue, name: String) raises -> Bool:
    """The door's `_pg_bool`: a bool or an int."""
    if v.kind != SCHEMA_VALUE_BOOL and v.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + name + " must be a bool")
    return v.number != 0.0


def _pg_apply_spec(kind: Int, spec: ParamGroupSpec, gi: Int, mut req: OpsOptimizerRequest,
                   mut ext: OpsOptimizerExtras) raises:
    """The door's `_pg_apply` over a ParamGroup's given keys, in their order."""
    var where = "param_groups[" + String(gi) + "]"
    for k in range(len(spec.keys)):  # driver-loop: over one group's keys (construction, once)
        var key = spec.keys[k].copy()
        pg_admit_key(kind, key, gi)
        ref v = spec.values[k]
        var name = where + "['" + key + "']"
        if key == "params":
            continue
        elif key == "lr":
            req.lr = _pg_number(v, name)
        elif key == "weight_decay":
            req.weight_decay = _pg_number(v, name)
        elif key == "momentum":
            req.momentum = _pg_number(v, name)
        elif key == "nesterov":
            req.nesterov = _pg_flag(v, name)
        elif key == "dampening":
            req.dampening = _pg_number(v, name)
        elif key == "betas":
            if v.kind != SCHEMA_VALUE_NUMBERS or len(v.numbers) != 2:
                raise Error("ValueError: " + name + " must be a pair (beta1, beta2)")
            req.beta1 = Float32(v.numbers[0])
            req.beta2 = Float32(v.numbers[1])
        elif key == "beta1":
            req.beta1 = _pg_number(v, name)
        elif key == "beta2":
            req.beta2 = _pg_number(v, name)
        elif key == "eps":
            req.eps = _pg_number(v, name)
        elif key == "alpha":
            ext.alpha = _pg_number(v, name)
        elif key == "centered":
            ext.centered = _pg_flag(v, name)
        elif key == "lr_decay":
            ext.lr_decay = _pg_number(v, name)
        elif key == "initial_accumulator_value":
            ext.initial_accumulator_value = _pg_number(v, name)


def _pg_dict_keys(a: SessionArgs, k: Int, prefix: String) -> List[String]:
    """The keys of DICT value k under `prefix`, the prefix taken off, in the dict's order."""
    var out = List[String]()
    if a.kind(k) != SCHEMA_VALUE_DICT:
        return out^
    ref v = _VP_SESSION(unsafe_from_address=a.at)[unsafe_offset=k]
    for j in range(len(v.keys)):  # driver-loop: over the state dict's leaves (once per load)
        if v.keys[j].startswith(prefix):
            out.append(String(v.keys[j][byte=prefix.byte_length():]))
    return out^


def _pg_session[E: Exec & Movable & Deinitable, KIND: Int](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], query: Int, a: SessionArgs, mut sink: SessionSink,
) raises:
    if query == _SOP_PG_OPTIMIZER:
        # finals: [0] param_groups, then Session.optimizer's seventeen arguments (the door's args[0 .. 16])
        var rest = SessionArgs(a.at + size_of[SchemaValue](), a.n - 1)
        var base = _optimizer_request(rest)
        if a.kind(0) != SCHEMA_VALUE_ESTIMATOR_LIST and a.kind(0) != SCHEMA_VALUE_ESTIMATOR:
            raise Error("TypeError: param_groups must be a list of dicts")
        ref listed = _VP_SESSION(unsafe_from_address=a.at)[unsafe_offset=0]
        var requests = List[OpsOptimizerRequest]()
        var extras = List[OpsOptimizerExtras]()
        var groups = List[List[Int]]()
        for gi in range(len(listed.handles)):  # driver-loop: over parameter groups (construction, once)
            var spec = param_group_read(Int(listed.handles[gi]))
            var where = "param_groups[" + String(gi) + "]"
            if not spec.has_params:
                raise Error("ValueError: " + where + " has no 'params'")
            var req = base[0]
            var ext = base[1]
            _pg_apply_spec(base[0].kind, spec, gi, req, ext)
            requests.append(req)
            extras.append(ext)
            if len(spec.ids) == 0 and len(spec.names) > 0:
                raise Error("TypeError: " + where + "['params'] must be a tensor handle or a list of tensor handles")
            for k in range(len(spec.ids)):  # driver-loop: over one group's handles (construction, once)
                if spec.ids[k] < 1:
                    raise Error("ValueError: " + where + "['params'] must be >= 1")
            groups.append(spec.ids.copy())
        sink.put_int(0, "optimizer", s[].param_group_optimizer(base[0], base[1], requests, extras, groups))
        return
    var o = a.integer(0, "optimizer", 1)
    if query == _SOP_PG_STATE_DICT:
        # torch's layout: state.<index>.<name>, param_groups.<g>.params (int64 [n]) and options, epoch
        var index = 0
        # lane core-state (row 13): torch's forms from the core (param_groups a list, each group's params a list, its
        # betas a tuple; state a mapping keyed by the parameter's integer index, the default)
        var nesting = ResultNesting()
        nesting.as_list(String("param_groups"), s[].pg_groups(o))
        for gi in range(s[].pg_groups(o)):  # driver-loop: over parameter groups
            var hs = s[].pg_group_params(o, gi)
            var indices = List[Int](capacity=len(hs))
            for k in range(len(hs)):  # driver-loop: over one group's parameters (state snapshots)
                indices.append(index)
                var snap = s[].optimizer_state_value(o, hs[k])
                var p = "state." + String(index) + "."
                _pg_put_i64(sink,p + "step", snap.step)
                if snap.kind == 3 or snap.kind == 4:
                    if snap.first != 0:
                        _pg_put_i64(sink,p + "momentum_buffer", snap.first)
                    if snap.second != 0:
                        _pg_put_i64(sink,p + ("square_avg" if snap.kind == 3 else "sum"), snap.second)
                    if snap.third != 0:
                        _pg_put_i64(sink,p + "grad_avg", snap.third)
                elif snap.kind != 0:
                    sink.put_f64(p + "beta1_power", Float64(snap.beta1_power))
                    sink.put_f64(p + "beta2_power", Float64(snap.beta2_power))
                    if snap.kind == 9:
                        sink.put_f64(p + "mu_product", Float64(snap.mu_product))
                    if snap.first != 0:
                        _pg_put_i64(sink,p + "exp_avg", snap.first)
                    if snap.second != 0:
                        _pg_put_i64(sink,p + ("exp_inf" if snap.kind == 8 else "exp_avg_sq"), snap.second)
                elif snap.first != 0:
                    _pg_put_i64(sink,p + "momentum_buffer", snap.first)
                index += 1
            var cfg = s[].pg_group_config(o, gi)
            var g = "param_groups." + String(gi) + "."
            nesting.as_list(g + "params", len(indices))
            sink.put_ids(g + "params", indices)
            sink.put_f64(g + "lr", Float64(cfg.lr))
            sink.put_f64(g + "weight_decay", Float64(cfg.weight_decay))
            if cfg.kind == OPT_SGD:
                sink.put_f64(g + "momentum", Float64(cfg.momentum))
                _pg_put_bool(sink,g + "nesterov", cfg.nesterov)
                sink.put_f64(g + "dampening", Float64(cfg.dampening))
            elif cfg.kind == OPT_RMSPROP:
                sink.put_f64(g + "alpha", Float64(cfg.alpha))
                sink.put_f64(g + "eps", Float64(cfg.eps))
                sink.put_f64(g + "momentum", Float64(cfg.momentum))
                _pg_put_bool(sink,g + "centered", cfg.centered)
            elif cfg.kind == OPT_ADAGRAD:
                sink.put_f64(g + "eps", Float64(cfg.eps))
                sink.put_f64(g + "lr_decay", Float64(cfg.lr_decay))
                sink.put_f64(g + "initial_accumulator_value", Float64(cfg.init_acc))
            else:
                var betas: List[Float64] = [Float64(cfg.beta1), Float64(cfg.beta2)]
                nesting.as_tuple(g + "betas", 2)
                _pg_put_f64s(sink, g + "betas", betas)
                if cfg.kind != OPT_LION:
                    sink.put_f64(g + "eps", Float64(cfg.eps))
        _pg_put_i64(sink,"epoch", s[].pg_epoch(o))
        var nested = nesting.fields()
        for i in range(len(nested)):  # small-loop(the three reserved fields)
            sink.put_field(nested[i].copy())
        return
    # _SOP_PG_LOAD_STATE_DICT: finals [0] optimizer, [1] the state dict's numeric leaves (a DICT, dotted keys)
    if a.kind(1) != SCHEMA_VALUE_DICT:
        raise Error("ValueError: load_optimizer_state_dict takes the dict optimizer_state_dict returned "
                    + "(keys 'state' and 'param_groups')")
    var n = s[].pg_groups(o)
    var saved_groups = 0
    while len(_pg_dict_keys(a, 1, "param_groups." + String(saved_groups) + ".")) > 0:  # driver-loop: over saved groups
        saved_groups += 1
    if saved_groups == 0:
        raise Error("ValueError: load_optimizer_state_dict takes the dict optimizer_state_dict returned "
                    + "(keys 'state' and 'param_groups')")
    if saved_groups != n:
        raise Error("ValueError: the state has " + String(saved_groups) + " parameter groups and this "
                    + "optimizer has " + String(n))
    var requests = List[OpsOptimizerRequest]()
    var extras = List[OpsOptimizerExtras]()
    var params = List[List[Int]]()
    var saved_index = List[List[Int]]()
    for gi in range(n):  # driver-loop: over parameter groups (every check before any change)
        var where = "param_groups[" + String(gi) + "]"
        var keys = _pg_dict_keys(a, 1, "param_groups." + String(gi) + ".")
        var indices = List[Int]()
        var found = False
        while True:  # driver-loop: over the group's saved parameter indices
            var x = a.dict_number(1, "param_groups." + String(gi) + ".params." + String(len(indices)), found)
            if not found:
                break
            indices.append(Int(x))
        if len(indices) == 0:
            raise Error("ValueError: the state's " + where + " has no 'params'")
        var hs = s[].pg_group_params(o, gi)
        if len(indices) != len(hs):
            raise Error("ValueError: the state's " + where + " has " + String(len(indices)) + " parameters "
                        + "and this optimizer's has " + String(len(hs)))
        var now = s[].pg_group_request(o, gi)
        var req = now[0]
        var ext = now[1]
        # the group's saved options (every key but params), as `_pg_apply` reads them
        var spec = ParamGroupSpec()
        for j in range(len(keys)):  # driver-loop: over the group's saved keys
            var key = keys[j].copy()
            if key.startswith("params."):
                continue
            if key == "betas.1":
                continue
            var value = a.dict_number(1, "param_groups." + String(gi) + "." + key, found)
            if key == "betas.0":
                var second = a.dict_number(1, "param_groups." + String(gi) + ".betas.1", found)
                var pair = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
                pair.numbers.append(value)
                pair.numbers.append(second)
                spec.keys.append(String("betas"))
                spec.values.append(pair^)
                continue
            spec.keys.append(key.copy())
            var is_flag = key == "nesterov" or key == "centered"
            spec.values.append(SchemaValue(SCHEMA_VALUE_BOOL if is_flag else SCHEMA_VALUE_FLOAT, value, String("")))
        _pg_apply_spec(req.kind, spec, gi, req, ext)
        s[].pg_load_group(o, gi, req, ext, False)
        requests.append(req)
        extras.append(ext)
        params.append(hs^)
        saved_index.append(indices^)
    var found_epoch = False
    var epoch_value = a.dict_number(1, "epoch", found_epoch)
    var epoch = -1
    if found_epoch:
        if epoch_value != epoch_value or epoch_value != Float64(Int(epoch_value)):
            raise Error("TypeError: epoch must be an integer")
        epoch = Int(epoch_value)
        if epoch < 0:
            raise Error("ValueError: epoch must be >= 0")
    for gi in range(n):  # driver-loop: over parameter groups (the settings, then each parameter's state)
        s[].pg_load_group(o, gi, requests[gi], extras[gi], True)
        for k in range(len(params[gi])):  # driver-loop: over one group's parameters (state restores)
            var p = "state." + String(saved_index[gi][k]) + "."
            var found = False
            var step = a.dict_number(1, p + "step", found)
            if not found:
                continue
            var kind = requests[gi].kind
            var first = 0
            var second = 0
            var third = 0
            var beta1 = Float32(1)
            var beta2 = Float32(1)
            var mu = Float32(1)
            if kind == 0:
                var v = a.dict_number(1, p + "momentum_buffer", found)
                first = Int(v) if found else 0
            elif kind == 3 or kind == 4:
                var v = a.dict_number(1, p + "momentum_buffer", found)
                first = Int(v) if found else 0
                v = a.dict_number(1, p + ("square_avg" if kind == 3 else "sum"), found)
                second = Int(v) if found else 0
                v = a.dict_number(1, p + "grad_avg", found)
                third = Int(v) if found else 0
            else:
                var v = a.dict_number(1, p + "exp_avg", found)
                first = Int(v) if found else 0
                v = a.dict_number(1, p + ("exp_inf" if kind == 8 else "exp_avg_sq"), found)
                second = Int(v) if found else 0
                v = a.dict_number(1, p + "beta1_power", found)
                if not found:
                    raise Error("KeyError: 'beta1_power'")
                beta1 = Float32(v)
                v = a.dict_number(1, p + "beta2_power", found)
                if not found:
                    raise Error("KeyError: 'beta2_power'")
                beta2 = Float32(v)
                if kind == 9:
                    v = a.dict_number(1, p + "mu_product", found)
                    if not found:
                        raise Error("KeyError: 'mu_product'")
                    mu = Float32(v)
            if step != step or step != Float64(Int(step)):
                raise Error("TypeError: step must be an integer")
            if Int(step) < 0:
                raise Error("ValueError: step must be >= 0")
            s[].load_optimizer_state(o, params[gi][k],
                                     OpsOptimizerRestoreRequest(Int(step), first, second, third, beta1, beta2, mu))
    if epoch >= 0:
        s[].pg_set_epoch(o, epoch)


# ---------------------------------------------------------------- an estimator's call, as its reference writes it
#
# lane w907 (docs/plans/SCIENTIFIC_COMPOSITION.md (f.b)): what a call of a class or of an estimator's member needs before
# autograd/function_bind.mojo binds it, read from the signature the class and the method publish
# (tools/ops/gen_member_schema.py `class_signature_text`, `member_signature_text`):
#   an estimator of the session given to another (s.GridSearchCV(s.Ridge(), {..}), a Pipeline's steps, a function's
#     estimator=): the tensor that is it becomes the library's own object, which the binder writes by its settings
#     ({"@make": "Ridge", ..}), as it writes one made outside the session. One that is not as its construction made it
#     (fitted, answered by another, made of fitted ones) goes as the state it is (`_state_given`; lane w907a)
#   a data frame (`_frames_put`; lane w907a): {"@table": its columns' names, "@array": the matrix} for one of numbers, which
#     the binder is given as that matrix, or {"@table": the names, "@columns": [..]}, each column an array or a list of
#     cells; names None: a frame whose columns are not named by texts. X's names go beside it, "feature_names_in"
#   *steps (make_pipeline(s.StandardScaler(), s.Ridge())): the arguments by position are one list
#   a setting by position past the class's "*": refused in Python's words
#   a flag that selects another method (predict(x, return_std=True)): that method is called, its answers in the
#     reference's order
# CARE: once per call of a function in a session, never per replayed call and nothing per element: one pass over the
# call's argument nodes and one dictionary read a tensor among them, only in a session that holds an estimator.

#: FnSignature.given_by of a class's or a member's signature (autograd/function_bind.mojo GIVEN_*; a function's rules never
#: hold these): a flag and the method it selects; the refusal of two flags; the settings without a default and *args
comptime _GIVEN_METHOD = 16
comptime _GIVEN_REFUSAL = 17
comptime _GIVEN_REQUIRED = 32
#: a data frame's columns beside its names (block note above)
comptime _COLUMNS_MARK = "@columns"


struct _Asked(Movable):
    """One call of a session as it is bound: the path, the arguments by position and by name, the tensors a C caller
    listed; and the order of the answer's outputs where a flag chose the method (else none)."""
    var name: String
    var positional: SchemaValue
    var arguments: SchemaValue
    var listed: List[Int]
    var order: List[String]

    def __init__(out self, var name: String, var positional: SchemaValue, var arguments: SchemaValue,
                 var listed: List[Int]):
        self.name = name^
        self.positional = positional^
        self.arguments = arguments^
        self.listed = listed^
        self.order = List[String]()


def _nothing() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _member_signature_read(path: Int, text: String) raises -> FnSignature:
    """The published signature of a class or a member: its arguments by position, and what stands after the first "|"."""
    var bar = text.find("|")
    if bar < 0:
        return fn_member_signature(path, text)
    var sig = fn_member_signature(path, String(text[byte=:bar]))
    var rest = String(text[byte=bar + 1:])
    if path == PATH_CLASS:
        var parts = _cut(rest, 124)  # "|": the settings without a default | *args' setting | the class it makes
        sig.given.append(String("@required"))
        sig.given_by.append(_GIVEN_REQUIRED + atol(parts[0]))
        sig.given_as.append(parts[1].copy())
        sig.kwds_class = parts[2].copy()
        return sig^
    var second = rest.find("|")
    var flags = _cut(String(rest[byte=:second]) if second >= 0 else rest.copy(), 44)  # ","
    for k in range(len(flags)):  # small-loop(a method's flags: one or two)
        var at = flags[k].find("=")
        sig.given.append(String(flags[k][byte=:at]))
        sig.given_by.append(_GIVEN_METHOD)
        sig.given_as.append(String(flags[k][byte=at + 1:]))
    if second >= 0:
        sig.given.append(String("@exclusive"))
        sig.given_by.append(_GIVEN_REFUSAL)
        sig.given_as.append(String(rest[byte=second + 1:]))
    return sig^


def _signed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, mut composed: Bool,
) raises -> Int:
    """What `name` names (PATH_*), the signature of a class or a member read at its first call in this session. The names of
    X's columns and the hash of the model are attributes every class has, which no schema row lists. `composed` (audit
    w1106a): the path is a method of an estimator over others that a recording session also runs as its members' nodes
    (autograd/member_compose.mojo): asked of the class's family ONCE, at the path's first call in a session that records, and
    kept in the signature; a later call reads the word with the path, in the one dictionary read it made before. A session that
    records nothing asks no family and opens no library for it (audit w1106j: it asked when the signature was read); an
    estimator's member there pays one test of the tape's word."""
    if name in s[].fnn.signatures:
        ref kept = s[].fnn.signatures[name]
        var known = kept.path
        var said = kept.composed
        if said == COMPOSED_UNASKED and s[].tape.is_recording():
            said = COMPOSED_YES if member_compose_serves(s, name) else COMPOSED_NOT
            s[].fnn.signatures[name].composed = said
        composed = said == COMPOSED_YES
        return known
    var text = String("")
    var path = PATH_MEMBER
    if not name.endswith(".feature_names_in_") and not name.endswith(".model_sha256"):
        path = verify_c_member_signature(name, text)
    composed = False
    if path != PATH_FUNCTION:
        var sig = _member_signature_read(path, text)
        if path == PATH_MEMBER:
            sig.composed = COMPOSED_UNASKED
            if s[].tape.is_recording():
                composed = member_compose_serves(s, name)
                sig.composed = COMPOSED_YES if composed else COMPOSED_NOT
        s[].fnn.signatures[name] = sig^
    return path


def _state_given[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], who: String, h: Int, mut lent: Bool,
) raises -> Int:
    """The library's state that tensor `h` stands for, 0 for a tensor of numbers; one that a later fit took over is refused
    in words. `lent`: its settings do not say what it is (it was fitted or changed, another state answered it, or an
    estimator it was made of was), so it goes as the session's own state, which a program makes again at every run."""
    var slot = s[]._slot(h)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        return 0
    var part = s[].fnn.records[ri].member.place(s[].fnn.output_of(slot))
    if part < -1:
        return 0
    var state = s[].fnn.records[ri].member.state
    var moved = s[].fnn.records[ri].member.moved
    if part >= 0:  # a state another state answered (best_estimator_)
        state = s[].fnn.records[ri].member.answered[part].state
        moved = s[].fnn.records[ri].member.answered[part].moved
    if state == 0:
        raise Error(member_state_refusal(who, moved))
    ref plan = s[].fnn.plans[s[].fnn.records[ri].plan]
    lent = part >= 0 or plan.member.kind != MEMBER_NEW or plan.n_inputs > 0
    return state


def _estimators_put[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], who: String, mut v: SchemaValue, own: Int, listed: List[Int],
    mut gone: List[Int],
) raises -> Bool:
    """Every tensor of tree `v` that is an estimator of the session, a leaf or {"@input": i} of `listed` (then `i` into
    `gone`), either alone or in the saved form's {"@state": ..}, as the library's object it stands for, with the tensor
    itself as the leaf's count where the object goes as the session's state (`_state_given`: the binder names that tensor);
    node `own`, the estimator the call is made on, left as it is. Whether an argument is a data frame (`_framed`)."""
    var at = List[Int]()
    var widths = List[Int]()
    var states = List[Int]()
    var tensors = List[Int]()
    var frames = False
    var n = len(v.numbers)
    var j = 0
    while j < n:  # small-loop(one call's argument nodes)
        if j == own:
            j = _next(v, j)
            continue
        var h = 0
        var which = -1
        var k = j  # (the tensor's own node)
        if _kind(v, j) == _TREE_DICT and j > 0 and j + 2 < n and v.texts[j + 1].startswith("@"):
            if _count(v, j) == 2:
                frames = frames or _framed(v, j)
            elif _count(v, j) == 1 and v.texts[j + 1] == FN_STATE_MARK:
                k = j + 2
        if _kind(v, k) == _TREE_TENSOR:
            h = Int(v.exact[2 * k + 1])
        elif (_kind(v, k) == _TREE_DICT and _count(v, k) == 1 and k + 2 < n and v.texts[k + 1] == FN_INPUT_MARK
                and _kind(v, k + 2) == SCHEMA_VALUE_INT):
            which = Int(v.exact[2 * k + 5])
            h = listed[which] if which >= 0 and which < len(listed) else 0
        var lent = False
        var state = _state_given(s, who, h, lent) if h > 0 else 0
        if state == 0:
            j += 1
            continue
        at.append(j)
        widths.append(k - j + (1 if which < 0 else 3))
        states.append(state)
        tensors.append(h if lent else 0)
        if which >= 0:
            gone.append(which)
        j += widths[len(widths) - 1]
    if len(at) == 0:
        return frames
    var made = SchemaValue(_VALUE_TREE, 1.0, String(""))
    var first = 0
    for k in range(len(at)):  # small-loop(the estimators given: one or a few)
        _copied(v, first, at[k], made)
        made.exact.append(Int64(SCHEMA_VALUE_ESTIMATOR | (tensors[k] << 8)))
        made.exact.append(Int64(states[k]))
        made.numbers.append(0.0)
        made.texts.append(String(""))
        first = at[k] + widths[k]
    _copied(v, first, n, made)
    swap(v, made)
    return frames


def _framed(v: SchemaValue, j: Int) raises -> Bool:
    """Whether node j is a data frame as an adapter gives one (block note above)."""
    return (_member(v, j, FN_TABLE_MARK) >= 0
            and (_member(v, j, FN_ARRAY_MARK) >= 0 or _member(v, j, String(_COLUMNS_MARK)) >= 0))


def _frame_laid(who: String, v: SchemaValue, j: Int, is_x: Bool, mut laid: SchemaValue, mut names: SchemaValue) raises:
    """Data frame `j` as the binder reads it, next in `laid`: the matrix alone for one of numbers, as a matrix without names is
    given, or {"@table": {name: column, ..}}, a name that is missing or comes twice replaced by the column's place. `names`:
    of X, its columns' names as they were given."""
    var called = _member(v, j, FN_TABLE_MARK)
    var matrix = _member(v, j, FN_ARRAY_MARK)
    if is_x:
        _copied(v, called, _next(v, called), names)
    if matrix >= 0:
        _copied(v, matrix, _next(v, matrix), laid)
        return
    var columns = _items(v, _member(v, j, String(_COLUMNS_MARK)))
    var texts = List[Int]()
    if _listed(v, called):
        texts = _items(v, called)
        if len(texts) != len(columns):
            raise Error("ValueError: " + who + ": a table of " + String(len(columns)) + " columns has " + String(len(texts))
                + " names")
    var table = _root(_TREE_DICT, 1)
    _copied(table, 0, 1, laid)
    _named(FN_TABLE_MARK, laid)
    var inner = _root(_TREE_DICT, len(columns))
    _copied(inner, 0, 1, laid)
    var seen = Dict[String, Int]()
    for k in range(len(columns)):  # small-loop(the table's columns, once per call)
        var name = v.texts[texts[k]].copy() if len(texts) > 0 else String(k)
        if name in seen:
            name += "." + String(k)
        seen[name] = k
        _named(name, laid)
        _copied(v, columns[k], _next(v, columns[k]), laid)


def _is_x(sig: FnSignature, name: String) -> Bool:
    """Whether an argument given by `name` is the method's X (raw_documents)."""
    for k in range(sig.positional):  # small-loop(the method's arguments by position)
        if sig.taken[k].takes(name):
            return sig.taken[k].names[0] == "X"
    return name == "X"


def _frames_put(sig: FnSignature, marked: Bool, mut asked: _Asked) raises:
    """The call's data frames as the binder reads them, and X's column names among the values by name. Only for a call that is
    given one: one more copy of its argument nodes."""
    var names = SchemaValue(_VALUE_TREE, 1.0, String(""))
    if asked.positional.kind == _VALUE_TREE and _listed(asked.positional, 0):
        ref v = asked.positional
        var items = _items(v, 0)
        var own = 0 if marked else 1  # (the estimator itself is the first by position)
        var laid = _root(_TREE_LIST, len(items))
        for k in range(len(items)):  # small-loop(the call's values by position)
            if _framed(v, items[k]):
                var x = k >= own and k - own < sig.positional and sig.taken[k - own].names[0] == "X"
                _frame_laid(asked.name, v, items[k], x, laid, names)
            else:
                _copied(v, items[k], _next(v, items[k]), laid)
        swap(asked.positional, laid)
    var given = _members_of(asked.arguments)
    if given > 0:
        ref w = asked.arguments
        var laid = _root(_TREE_DICT, given)
        var at = 1
        for _ in range(given):  # small-loop(the call's named values)
            _copied(w, at, at + 1, laid)
            if _framed(w, at + 1):
                _frame_laid(asked.name, w, at + 1, _is_x(sig, w.texts[at]), laid, names)
            else:
                _copied(w, at + 1, _next(w, at + 1), laid)
            at = _next(w, at + 1)
        swap(asked.arguments, laid)
    if len(names.numbers) == 0:  # (no frame was X)
        return
    var more = _root(_TREE_DICT, given + 1)
    if given > 0:
        _copied(asked.arguments, 1, len(asked.arguments.numbers), more)
    _named(String(MEMBER_FEATURE_NAMES), more)
    _copied(names, 0, len(names.numbers), more)
    swap(asked.arguments, more)


def _input_nodes(v: SchemaValue) raises -> List[Int]:
    """The nodes that number a tensor a C caller listed: the numbers beside "@input" and "@value"."""
    var nodes = List[Int]()
    for j in range(len(v.numbers)):  # small-loop(one call's argument nodes)
        if _kind(v, j) != _TREE_DICT:
            continue
        var at = j + 1
        for _ in range(_count(v, j)):  # small-loop(one mapping's members)
            if v.texts[at] == FN_INPUT_MARK or v.texts[at] == FN_VALUE_MARK:
                if _kind(v, at + 1) == SCHEMA_VALUE_INT:
                    nodes.append(at + 1)
                elif _listed(v, at + 1):
                    var items = _items(v, at + 1)
                    for k in range(len(items)):  # small-loop(a list's tensors)
                        if _kind(v, items[k]) == SCHEMA_VALUE_INT:
                            nodes.append(items[k])
            at = _next(v, at + 1)
    return nodes^


def _listed_again(mut v: SchemaValue, mut w: SchemaValue, mut listed: List[Int], gone: List[Int]) raises:
    """The tensors a C caller listed without those that were estimators given to another (`gone`), unless a further argument
    names one, and the numbers of the others."""
    var in_v = _input_nodes(v)
    var in_w = _input_nodes(w)
    var drop = List[Bool](length=max(len(listed), 1), fill=False)
    for k in range(len(gone)):  # small-loop(the estimators given)
        drop[gone[k]] = True
    for k in range(len(in_v) + len(in_w)):  # small-loop(the call's tensors)
        var which = Int(v.exact[2 * in_v[k] + 1] if k < len(in_v) else w.exact[2 * in_w[k - len(in_v)] + 1])
        if which >= 0 and which < len(listed):
            drop[which] = False
    var numbers = List[Int](length=max(len(listed), 1), fill=-1)
    var kept = List[Int]()
    for i in range(len(listed)):  # small-loop(as above)
        if not drop[i]:
            numbers[i] = len(kept)
            kept.append(listed[i])
    for k in range(len(in_v)):  # small-loop(as above; a number past the list is left for the binder to refuse)
        var which = Int(v.exact[2 * in_v[k] + 1])
        if which >= 0 and which < len(listed):
            v.exact[2 * in_v[k] + 1] = Int64(numbers[which])
    for k in range(len(in_w)):  # small-loop(as above)
        var which = Int(w.exact[2 * in_w[k] + 1])
        if which >= 0 and which < len(listed):
            w.exact[2 * in_w[k] + 1] = Int64(numbers[which])
    listed = kept^


def _true(v: SchemaValue, j: Int) -> Bool:
    """Whether a flag's value is true."""
    if _kind(v, j) == SCHEMA_VALUE_INT:
        return v.exact[2 * j + 1] != Int64(0)
    return (_kind(v, j) == SCHEMA_VALUE_BOOL or _kind(v, j) == SCHEMA_VALUE_FLOAT) and v.numbers[j] != 0.0


def _members_of(w: SchemaValue) -> Int:
    """How many arguments are given by name."""
    return _count(w, 0) if w.kind == _VALUE_TREE and _kind(w, 0) == _TREE_DICT else 0


def _flag_method(sig: FnSignature, marked: Bool, mut asked: _Asked) raises:
    """The method a flag of the call selects in place of the one it names (GaussianProcessRegressor.predict's return_std),
    and the order its reference gives the answers in; the flags are then no arguments. Given by name, or by position after
    the method's own arguments. Two flags are refused in the class's words."""
    ref w = asked.arguments
    ref v = asked.positional
    var places = List[Int]()
    if v.kind == _VALUE_TREE and _listed(v, 0):
        places = _items(v, 0)
    var own = sig.positional + (0 if marked else 1)  # (the estimator itself is the first by position)
    var chosen = -1
    var names = List[String]()
    var given = 0
    for k in range(len(sig.given)):  # small-loop(the method's flags: one or two)
        if sig.given_by[k] != _GIVEN_METHOD:
            if given > 1:
                raise Error(sig.given_as[k])
            continue
        names.append(sig.given[k].copy())
        var on = False
        var at = own + len(names) - 1
        if at < len(places):
            on = _true(v, places[at])
        if _members_of(w) > 0:
            var named = _member(w, 0, sig.given[k])
            if named >= 0 and at < len(places):
                raise Error("TypeError: " + asked.name + "() got multiple values for argument '" + sig.given[k] + "'")
            on = on or (named >= 0 and _true(w, named))
        if on:
            given += 1
            chosen = k
    if len(places) > own and len(places) <= own + len(names):
        var fewer = _root(_TREE_LIST, own)
        _copied(v, 1, places[own], fewer)
        swap(asked.positional, fewer)
    var others = List[Int]()
    var at = 1
    for _ in range(_members_of(w)):  # small-loop(the call's named values)
        if w.texts[at] not in names:
            others.append(at)
        at = _next(w, at + 1)
    if len(others) < _members_of(w):
        var rest = _root(_TREE_DICT, len(others))
        for k in range(len(others)):  # small-loop(as above)
            _copied(w, others[k], _next(w, others[k] + 1), rest)
        swap(asked.arguments, rest)
    if chosen < 0:
        return
    var parts = _cut(sig.given_as[chosen], 61)  # "=": the method, then its answers in the reference's order
    asked.name = String(asked.name[byte=:asked.name.rfind(".") + 1]) + parts[0]
    for k in range(1, len(parts)):  # small-loop(the method's outputs)
        asked.order.append(parts[k].copy())


def _settings_by_position(sig: FnSignature, mut asked: _Asked) raises:
    """A class's arguments by position: those of *args as the one list they are, and more than the class takes refused in
    Python's words (scikit-learn's keyword-only settings: `KMeans(4, 10)`)."""
    if asked.positional.kind != _VALUE_TREE or not _listed(asked.positional, 0):
        return
    ref v = asked.positional
    ref w = asked.arguments
    var given = _count(v, 0)
    var required = 0
    var star = String("")
    if len(sig.given) > 0:
        required = sig.given_by[0] - _GIVEN_REQUIRED
        star = sig.given_as[0].copy()
    var named = _members_of(w)
    if star.byte_length() > 0:
        if given == 0:
            return
        if named > 0 and _member(w, 0, star) >= 0:
            raise Error("TypeError: " + asked.name + "() got multiple values for argument '" + star + "'")
        var one = _root(_TREE_DICT, 1 + named)
        _named(star, one)
        var items = _root(_TREE_LIST, given)
        _copied(items, 0, 1, one)
        _copied(v, 1, len(v.numbers), one)
        if named > 0:
            _copied(w, 1, len(w.numbers), one)
        swap(asked.arguments, one)
        var none = _nothing()
        swap(asked.positional, none)
        return
    var takes = len(sig.settings)
    if given <= takes:
        return
    # (Python counts the object itself, and says how many keyword-only arguments came beside the others)
    var own = 0 if sig.kwds_class.byte_length() > 0 else 1
    var keywords = 0
    var at = 1
    for _ in range(named):  # small-loop(the call's named values)
        if w.texts[at] not in sig.settings:
            keywords += 1
        at = _next(w, at + 1)
    var words = "TypeError: " + asked.name + (".__init__() takes " if own == 1 else "() takes ")
    if required < takes:
        words += "from " + String(required + own) + " to "
    words += String(takes + own) + (" positional argument but " if required == takes and takes + own == 1
                                    else " positional arguments but ") + String(given + own)
    if keywords > 0:
        words += " positional argument" + ("s" if given + own > 1 else "") + " (and " + String(keywords)
        words += " keyword-only argument" + ("s" if keywords > 1 else "") + ")"
    raise Error(words + (" were given" if given + own + keywords > 1 else " was given"))


def _estimator_asked[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: Int, mut asked: _Asked,
) raises:
    """The call `asked` made ready for the binder (block note above)."""
    if asked.positional.kind != SCHEMA_VALUE_NONE:
        var given = _nothing()
        swap(given, asked.positional)
        asked.positional = fn_tree(given^, String(_BY_PLACE))
    if asked.arguments.kind != SCHEMA_VALUE_NONE:
        var given = _nothing()
        swap(given, asked.arguments)
        asked.arguments = fn_named_values(given^)
    var marked = _members_of(asked.arguments) > 0 and fn_of_estimator(asked.arguments)
    var own_place = -1
    var own_name = -1
    if path == PATH_MEMBER and marked:
        own_name = _member(asked.arguments, 0, FN_STATE_MARK)
    elif path == PATH_MEMBER and asked.positional.kind == _VALUE_TREE and _listed(asked.positional, 0):
        own_place = 1 if _count(asked.positional, 0) > 0 else -1
    var gone = List[Int]()
    var frames = _estimators_put(s, asked.name, asked.positional, own_place, asked.listed, gone)
    if _estimators_put(s, asked.name, asked.arguments, own_name, asked.listed, gone):
        frames = True
    if len(gone) > 0:
        _listed_again(asked.positional, asked.arguments, asked.listed, gone)
    if frames and path == PATH_MEMBER:
        _frames_put(s[].fnn.signatures[asked.name], marked, asked)
    if path == PATH_CLASS and not marked:
        _settings_by_position(s[].fnn.signatures[asked.name], asked)
    elif path == PATH_MEMBER and len(s[].fnn.signatures[asked.name].given) > 0:
        _flag_method(s[].fnn.signatures[asked.name], marked, asked)  # (read where the session keeps it, as above)
        var unread = False
        _ = _signed(s, asked.name, unread)


def _in_reference_order(order: List[String], leading: Int, mut outs: List[Int], mut names: List[String],
                        mut classes: List[String]):
    """The answer's first tensors in the reference's order (predict(x, return_std=True): the mean, then the deviation, which
    the one call answers the other way round)."""
    if len(order) != leading or leading < 2:
        return
    var at = List[Int]()
    for k in range(leading):  # small-loop(the method's outputs: two)
        for j in range(leading):  # small-loop(as above)
            if names[j] == order[k]:
                at.append(j)
    if len(at) != leading:
        return
    var outs0 = outs.copy()
    var names0 = names.copy()
    var classes0 = classes.copy()
    for k in range(leading):  # small-loop(as above)
        outs[k] = outs0[at[k]]
        names[k] = names0[at[k]].copy()
        classes[k] = classes0[at[k]].copy()


def _texts_beside[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, mut sink: SessionSink,
) raises -> Bool:
    """The texts that tensor `h` stands for (autograd/member_node.mojo AN ANSWER OF TEXTS), into `sink`; False for a tensor
    that stands for none."""
    var slot = s[]._slot(h)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        return False
    var name = s[].fnn.records[ri].out_names[s[].fnn.output_of(slot)].copy()
    if not name.endswith("." + String(MEMBER_TEXTS_OUTPUT)):
        return False
    var wanted = String(name[byte=:name.rfind("@")]) + "texts"
    for k in range(len(s[].fnn.records[ri].out_names)):  # small-loop(one call's outputs)
        if s[].fnn.records[ri].out_names[k] != wanted:
            continue
        var o = s[].fnn.records[ri].outs[k]
        var field = result_at(o.result)[].arrays[o.field].copy()
        field.name = String("array")
        sink.put_field(field^)
        return True
    return False


# ---------------------------------------------------------------- the Session's methods


def _session_method[E: Exec & Movable & Deinitable, KIND: Int](
    slot: _SlotPtr, handle: Int, query: Int, a: SessionArgs, arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """One Session method (query = the door's frontend code). Order and words: bindings/
    autograd_ops_frontend_pyapi_door.mojo `ops_session_call_admitted_py`."""
    if query == _SOP_CLOSE:
        # ops door:805: close is idempotent; every later call is refused "this session is closed"
        if slot[].addr != 0:
            var sid = slot[].sid
            slot[].addr = 0
            ops_session_close[E, KIND](sid)
        return
    if query == _SOP_PROFILE_RESET:
        ag_profile_reset()
        return
    if query == _SOP_PROFILE_REPORT:
        sink.put_text("report", ag_profile_report())
        return
    var s = _session_ptr[E](slot)
    var sid = slot[].sid
    # the eager operations first: the hot path of NN_SURFACE 12 row C1 (one dispatch, no lookup)
    if query == _SOP_EMBEDDING or query == _SOP_TAKE:
        if arrays.given(0):
            # ops door:1459: the index operand given as an ARRAY (not an ids() tensor): its words are read by the
            # operation itself (ints [address, numpy dtype number, itemsize, rows, cols, s0, s1, option])
            var code = 32 if query == _SOP_EMBEDDING else 41
            slot[].hs.clear()
            slot[].ints.clear()
            slot[].fs.clear()
            # lane w642 (N4): embedding(input, weight, ...) as torch: the table at slot 1; (N5) take(input, index) is
            # torch.take, input read flat (no axis: index_select is the axis form)
            slot[].hs.append(session_h(a, 1 if query == _SOP_EMBEDDING else 0))
            var option = -1 if a.nil(2) or query == _SOP_TAKE else a.integer(2, "padding_idx")
            if query == _SOP_EMBEDDING and not a.nil(2) and option < 0:
                raise Error("ValueError: padding_idx must be >= 0")
            var made = arrays.input(0, "indices", True, query == _SOP_TAKE)
            var src = made[0]
            var dtype_num = 9
            if src.kind == 0:  # CAST_KIND_UNSIGNED
                dtype_num = 2 if src.itemsize == 1 else (4 if src.itemsize == 2 else (6 if src.itemsize == 4 else 10))
            else:
                dtype_num = 1 if src.itemsize == 1 else (3 if src.itemsize == 2 else (5 if src.itemsize == 4 else 9))
            var words: List[Int] = [src.addr, dtype_num, src.itemsize, src.rows, src.cols, src.s0, src.s1, option]
            if query == _SOP_TAKE:
                sink.put_int(0, "result", session_take_flat(s[], slot[].hs[0], 0, words^, made[1].dims()))
                return
            session_embedding_options(a, words, slot[].fs)
            sink.put_int(0, "result", s[].op(code, slot[].hs, words, slot[].fs))
            return
    if session_eager[E, KIND](s[], sid, query, a, slot[].hs, slot[].ints, slot[].fs, sink):
        return
    if query == _SOP_RESET:
        s[].reset()
        if len(s[].fnn.records) > 0:
            # lane w878: the function nodes of the graph that ended (the RESULTs they kept, what function_report lists):
            # after the tape forgot every tensor that views one. One length test per public reset
            s[].fnn.release_records(s[].ex)
        return
    if query == _SOP_FREE:
        s[].free(session_h(a, 0))
        return
    if query == _SOP_ZERO_GRAD:
        # lane w601 (N3): (set_to_none=True), torch's zero_grad
        s[].zero_grad(a.nil(0) or a.truthy(0))
        return
    if query == _SOP_TENSOR or query == _SOP_IDS or query == _SOP_STATE:
        # ops door:894: the upload (Session.tensor / ids / state); the array is the block's first
        var as_ids = query == _SOP_IDS or (query == _SOP_STATE and a.truthy(0))
        var made = arrays.input(0, "x", as_ids, True)  # lane w642 (N5): a 1-D array keeps (n,), as torch.tensor
        var input = ProgramInput(made[0], made[1], List[Float64](), List[Int64]())
        var requires_grad = False
        if query == _SOP_TENSOR:
            requires_grad = a.truthy(0)
            if not a.nil(1):
                # lane w1456: (x, requires_grad=False, dtype=None), torch.tensor's dtype: 'float64' makes a tensor of
                # float64 numbers (the array's own bytes where it is float64), None and 'float32' the float32 one. One
                # read of one word a call of Session.tensor
                var dtype = a.word(1)
                if dtype == "float64":
                    sink.put_int(0, "result", s[].upload_wide(input.src, input.shape, requires_grad))
                    _ = input^
                    return
                if dtype != "float32":
                    raise Error("TypeError: tensor: dtype must be None, 'float32' or 'float64', got '" + dtype + "'")
        sink.put_int(0, "result", session_input_tensor(s[], input, as_ids, query == _SOP_STATE, requires_grad))
        _ = input^
        return
    if query == _SOP_TO:
        # lane w1456: (input, dtype), the cast between a float32 tensor and a float64 one (torch.Tensor.to(dtype))
        var width = a.word(1)
        if width != "float64" and width != "float32":
            raise Error("TypeError: to: dtype must be 'float64' or 'float32', got '" + width + "'")
        sink.put_int(0, "result", s[].wide_cast(session_h(a, 0, "input"), width == "float64"))
        return
    if query == _SOP_UPLOAD:
        # lane doors-device (P13): Session.upload(x, a): the host array `a` (the block's first) written into tensor x's
        # own words in place, refused for another shape (the old sequence device door's UPLOAD,
        # bindings/sequence_device_native_pack.mojo:262-268); the answer is x itself
        var h = session_h(a, 0)
        var made = arrays.input(0, "a", s[].holds_ids(h), True)  # w642 N5: tensor's own rank-1 reading
        s[].upload_into(h, made[0], made[1])
        sink.put_int(0, "result", h)
        return
    if query == _SOP_SHAPE:
        var sh = s[].array_shape(session_h(a, 0))  # (lane w1456: a float64 tensor's shape is its array's)
        var dims = List[Int64](capacity=sh.ndim)
        for k in range(sh.ndim):  # small-loop(sh.ndim: tensor rank): shape metadata
            dims.append(Int64(sh.d[k]))
        sink.put_int64s("shape", dims, 1)
        return
    if query == _SOP_NUMPY or query == _SOP_GRAD:
        _download_into(s[], session_h(a, 0), query == _SOP_GRAD, sink)
        return
    if query == _SOP_SCALAR:
        sink.value = Float64(s[].scalar(session_h(a, 0)))
        return
    if query == _SOP_BACKWARD:
        # lane w601 (PyTorch alignment N3; lane w601a: torch's signature, the accumulate= keyword removed, no
        # caller replaced through it: zero_grad() then backward() is that form): (loss, *, create_graph=False). The
        # gradients ADD to the stored ones, as torch's .grad (zero_grad or reset clears them; a leaf with no stored
        # gradient takes its first contribution in place, so single-backward code keeps its bits).
        # create_graph=True records the gradients, replacing the stored ones (the session's form of
        # torch.autograd.grad). One read of one word per call (no loop)
        if a.truthy(1):
            s[].backward_graph(a.integer(0, "loss", 1))
        else:
            s[].backward(a.integer(0, "loss", 1), True)
        return
    if query == _SOP_GRAD_TENSOR:
        sink.put_int(0, "result", s[].grad_handle(session_h(a, 0)))
        return
    if query == _SOP_VJP:
        # (output, inputs, v, create_graph)
        sink.put_ids("gradients", s[].vjp(a.integer(0, "output", 1), a.ints(1, "input", 1), a.integer(2, "v", 1),
                                         a.truthy(3)))
        return
    if query == _SOP_JVP or query == _SOP_HVP:
        # jvp (output, inputs, u); hvp (loss, params, v)
        var inputs = a.ints(1, "input", 1)
        var directions = a.ints(2, "direction", 1)
        if len(directions) != len(inputs):
            raise Error("ValueError: one direction is required per input")
        if query == _SOP_JVP:
            if s[].cbw.holds_rules():
                # lane w1418 (task T6): the graph holds a custom node: the product J u through it, by the double pull
                # with each rule run as recorded operations (autograd/session_second.mojo `session_jvp_rules`; before,
                # `cbw_first_order` refused it). One Bool read a call of jvp; a graph without one runs what it ran
                sink.put_int(0, "result", session_jvp_rules(s[], a.integer(0, "output", 1), inputs, directions))
            else:
                sink.put_int(0, "result", s[].jvp(a.integer(0, "output", 1), inputs, directions))
        elif s[].cbw.holds_rules():
            # lane w1401: the graph holds a custom node (a function of the library with its derivative rule): the
            # Hessian's product through it, by the rule recorded and bound to the graph (autograd/session_second.mojo).
            # One Bool read a call of hvp; a graph without one runs the statement it ran
            sink.put_ids("products", session_hvp_bound(s[], a.integer(0, "loss", 1), inputs, directions))
        else:
            sink.put_ids("products", s[].hvp(a.integer(0, "loss", 1), inputs, directions))
        return
    if query == _SOP_GRADIENT_REPORT:
        # (handles, *, values=True): the rows of bindings/autograd_gradient_diagnostics_pyapi_pack.mojo as JSON
        var report = gradient_report[E, KIND](sid, a.ints(0, "handle", 1), a.truthy(1))
        var doc = JsonDoc()
        var rows = json_add_array(doc)
        for j in range(len(report)):  # driver-loop: over requested gradient diagnostics
            var row = json_add_object(doc)
            json_put(doc, row, "handle", json_add_int(doc, report[j].handle))
            json_put(doc, row, "node", json_add_int(doc, report[j].node))
            json_put(doc, row, "operation", json_add_string(doc, report[j].operation))
            json_put(doc, row, "requires_grad", json_add_bool(doc, report[j].requires_grad))
            json_put(doc, row, "inference_value", json_add_bool(doc, report[j].inference_value))
            json_put(doc, row, "stale", json_add_bool(doc, report[j].stale))
            var dims = json_add_array(doc)
            for k in range(report[j].shape.ndim):  # small-loop(ndim: tensor rank, at most 8)
                json_push(doc, dims, json_add_int(doc, report[j].shape.d[k]))
            json_put(doc, row, "shape", dims)
            var parents = json_add_array(doc)
            for k in range(len(report[j].parents)):  # driver-loop: over original tape parent references
                json_push(doc, parents, json_add_int(doc, report[j].parents[k]))
            json_put(doc, row, "parents", parents)
            json_put(doc, row, "value", _summary(doc, report[j].value) if report[j].has_value else json_add_null(doc))
            json_put(doc, row, "gradient", _summary(doc, report[j].gradient) if report[j].available
                     else json_add_null(doc))
            json_put(doc, row, "reason", json_add_null(doc) if report[j].available
                     else json_add_string(doc, report[j].reason))
            json_put(doc, row, "available", json_add_bool(doc, report[j].available))
            json_push(doc, rows, row)
        sink.put_text("report", _json_text(doc, rows))
        return
    if query == _SOP_EXECUTION_PROFILE_BEGIN:
        s[].ex.execution_profile_begin()
        return
    if query == _SOP_EXECUTION_PROFILE_END:
        var p = s[].ex.execution_profile_end()
        var doc = JsonDoc()
        var d = _execution_profile_json(doc, p)
        sink.put_text("profile", _json_text(doc, d))
        return
    if query == _SOP_CAPTURE:
        # ops door:937: (inputs, outputs) -> a Program (a state of this family holding this session)
        var pid = s[].capture(a.ints(0, "input", 1), a.ints(1, "output", 1))
        var made = SessionSlot()
        made.kind = SESSION_KIND_PROGRAM
        made.owner = handle
        made.pid = pid
        sink.out_state = _STORE.mint(made^)
        sink.out_state_kind = SESSION_KIND_PROGRAM
        return
    if query == _SOP_LOAD_PROGRAM:
        # ops door:940: (path) -> a Program read from a file (inference sessions only)
        if s[].tape.is_recording():
            raise Error("ValueError: programs run in an inference session (Session(record=False))")
        var pid = ops_load_program[E, KIND](sid, a.text(0))
        var made = SessionSlot()
        made.kind = SESSION_KIND_PROGRAM
        made.owner = handle
        made.pid = pid
        sink.out_state = _STORE.mint(made^)
        sink.out_state_kind = SESSION_KIND_PROGRAM
        return
    if query == _SOP_LOAD_CONTROL:
        # ops door:863 (lane nn1b): load_control(path) -> Python's dict {kind, max_iterations, body, condition,
        # otherwise, optimizer, seed} (bindings/autograd_control_checkpoint_pyapi_pack.mojo `control_load_py`): the
        # three Programs are NEW STATES of this family holding this session (outputs 0-2, C55): body through
        # `out_state`, condition and otherwise as [kind, member handle] pairs in the slot's `more_states` (the core's
        # mint reads them right after the call: WIRING W1; otherwise's handle 0 for a while loop, which has none);
        # kind as text, max_iterations / optimizer absent for Python's None, seed an int (its 64 bits)
        var r = control_load[E, KIND](sid, a.text(0))
        var made_body = SessionSlot()
        made_body.kind = SESSION_KIND_PROGRAM
        made_body.owner = handle
        made_body.pid = r.ids[0]
        var minted = List[Int]()
        try:
            minted.append(_STORE.mint(made_body^))
            var made_cond = SessionSlot()
            made_cond.kind = SESSION_KIND_PROGRAM
            made_cond.owner = handle
            made_cond.pid = r.ids[1]
            minted.append(_STORE.mint(made_cond^))
            if r.kind == 0:
                var made_else = SessionSlot()
                made_else.kind = SESSION_KIND_PROGRAM
                made_else.owner = handle
                made_else.pid = r.ids[2]
                minted.append(_STORE.mint(made_else^))
        except error:
            for k in range(len(minted)):  # small-loop(the states made before the refusal: at most two)
                _ = _STORE.release(minted[k])
            for j in range(len(r.ids)):  # small-loop(the loaded programs: two or three)
                s[].program_free(r.ids[j])
            raise error^
        sink.out_state = minted[0]
        sink.out_state_kind = SESSION_KIND_PROGRAM
        slot[].more_states.clear()
        slot[].more_states.append(Int64(SESSION_KIND_PROGRAM))
        slot[].more_states.append(Int64(minted[1]))
        slot[].more_states.append(Int64(SESSION_KIND_PROGRAM))
        slot[].more_states.append(Int64(minted[2]) if len(minted) > 2 else Int64(0))
        sink.more_states = Int(slot[].more_states.unsafe_ptr())
        sink.more_count = 2
        sink.put_text("kind", String("while") if r.kind == 1 else String("if"))
        var limit = List[Int64]()
        if r.kind == 1:
            limit.append(Int64(r.limit))
        sink.put_int64s("max_iterations", limit, 0 if r.kind == 1 else 1)
        var optimizer = List[Int64]()
        if r.training:
            optimizer.append(Int64(r.optimizer))
        sink.put_int64s("optimizer", optimizer, 0 if r.training else 1)
        sink.put_int(6, "seed", Int(r.seed))
        return
    if query == _SOP_LOAD_WEIGHTS:
        # ops door:892 (lane nn1b): load_weights(path, names, *, source=None): the records are built in core
        # (autograd/session_weights_load.mojo; the door calls the same body for a path): a path's safetensors
        # checkpoint, or (source='torch', path None) the caller's named arrays; answers the handles in the order given
        var names = a.value(1)
        var source = String("") if a.nil(2) else a.text(2)
        var path_given = not a.nil(0)
        var handles = List[Int]()
        if path_given:
            handles = session_weights_checkpoint[E, KIND](sid, a.text(0), source, names)
        else:
            handles = session_weights_named_arrays[E, KIND](sid, source, names, arrays.arrays, arrays.count,
                arrays.ranks, arrays.shapes, arrays.dtypes, arrays.keys)
        sink.put_ids("handles", handles)
        return
    if query == _SOP_LOAD_TRAINING:
        # ops door:871: (path, *, source=None) -> the program (a state), the optimizer id, the parameter ids
        var expect = ProgramTrainingSource()
        var src_address = 0
        if not a.nil(1):
            var src_slot = _source_of_handle(a.handle_of(1), "Session.load_training")
            _need_sealed(src_slot[].spec, "a training checkpoint with source=")
            expect = batch_source_part_of(src_slot[].spec)
            src_address = Int(src_slot)
        var loaded = program_training_load[E, KIND](sid, a.text(0), expect)
        if src_address != 0:
            _reposition(_SlotPtr(unsafe_from_address=src_address), loaded.source.epoch, loaded.source.consumed)
        var made = SessionSlot()
        made.kind = SESSION_KIND_PROGRAM
        made.owner = handle
        made.pid = loaded.program
        made.array_at = loaded.array.copy()  # lane driver-gaps: THE ARRAY POSITION the next fit continues at
        sink.out_state = _STORE.mint(made^)
        sink.out_state_kind = SESSION_KIND_PROGRAM
        sink.put_int(1, "optimizer", loaded.optimizer)
        sink.put_ids("parameters", loaded.params)
        return
    # (Session.run, _SOP_PROGRAM_RUN: a Program's run, autograd/session_program_member.mojo; the entry sends it there)
    if query == _SOP_SCAN:
        # ops door:1119: (cell, xs, init_state, *, params, reverse, lengths, counter, checkpoint_every)
        var cell = _program_of_handle(a.handle_of(0), "scan: cell")
        var cell_owner = _SlotPtr(unsafe_from_address=_STORE.lookup(cell[].owner))
        if cell_owner[].addr == 0:
            raise Error("ValueError: scan: the cell's Session is closed")
        var one_state = a.is_int(2)
        var states = a.ints(2, "init_state", 1)
        var given = not a.nil(3)
        var params = List[Int]()
        if given:
            params = a.ints(3, "params", 1)
        var lengths = 0 if a.nil(5) else a.integer(5, "lengths", 1)
        var every = 0 if a.nil(7) else a.integer(7, "checkpoint_every")
        if not a.nil(7) and every < 1:
            raise Error("ValueError: scan: checkpoint_every must be a positive number of steps, or None")
        var got = session_scan[E, KIND](sid, cell_owner[].sid, cell[].pid, a.integer(1, "xs", 1), states, lengths,
                                        params, given, a.truthy(4), a.draw_key(6, s[].draws), every)
        sink.put_int(0, "ys", got[0])
        var finals = List[Int](capacity=len(got) - 1)
        for k in range(1, len(got)):  # driver-loop: over the final state handles
            finals.append(got[k])
        if one_state:
            sink.put_int(1, "final_state", finals[0])
        else:
            sink.put_ids("final_state", finals)
        return
    if query == _SOP_CHECKPOINT:
        # ops door:1156: (segment, *inputs, params=None, counter=0, recompute=True); `inputs` a tensor list (C52)
        var segment = _program_of_handle(a.handle_of(0), "checkpoint: segment")
        var seg_owner = _SlotPtr(unsafe_from_address=_STORE.lookup(segment[].owner))
        if seg_owner[].addr == 0:
            raise Error("ValueError: checkpoint: the segment's Session is closed")
        var given = not a.nil(2)
        var params = List[Int]()
        if given:
            params = a.ints(2, "params", 1)
        sink.put_ids("outputs", session_checkpoint[E, KIND](sid, seg_owner[].sid, segment[].pid,
                     a.ints(1, "input", 1), params, given, a.draw_key(3, s[].draws), a.truthy(4)))
        return
    if query == _SOP_SAVE_STATE:
        # ops door:944: (path, params, optimizer=None, *, seed=0, epoch=0, step=0)
        var params = a.ints(1, "handle", 1)
        if len(params) == 0:
            raise Error("ValueError: params must hold at least one tensor handle")
        var opt = 0 if a.nil(2) else a.integer(2, "optimizer", 1)
        if opt != 0:
            _ = s[]._opt_index(opt)
        var counters = List[Int]()
        a.seed_words(3, counters)
        counters.append(a.integer(4, "epoch", 0))
        counters.append(a.integer(5, "step", 0))
        _ = ops_save_state[E, KIND](sid, a.text(0), params, opt, counters)
        return
    if query == _SOP_LOAD_STATE:
        # ops door:959: (path, optimizer=None, requires_grad=True) -> params, seed, epoch, step
        var opt = 0 if a.nil(1) else a.integer(1, "optimizer", 1)
        if opt != 0:
            _ = s[]._opt_index(opt)
        var grad = a.truthy(2) and s[].recording()
        var r = ops_load_state[E, KIND](sid, a.text(0), grad, opt)
        sink.put_ids("params", r.handles)
        sink.put_int(1, "seed", (r.counters[1] << 32) | r.counters[0])
        sink.put_int(2, "epoch", r.counters[2])
        sink.put_int(3, "step", r.counters[3])
        return
    if query == _SOP_OPTIMIZER:
        var unpacked = _optimizer_request(a)
        sink.put_int(0, "optimizer", s[].optimizer_with(unpacked[0], unpacked[1]))
        return
    if query == _SOP_PG_OPTIMIZER or query == _SOP_PG_STATE_DICT or query == _SOP_PG_LOAD_STATE_DICT:
        _pg_session[E, KIND](s, query, a, sink)
        return
    if (query == _SOP_STEP or query == _SOP_SCHEDULER_STEP or query == _SOP_LEARNING_RATE
            or query == _SOP_OPTIMIZER_STATE or query == _SOP_LOAD_OPTIMIZER_STATE or query == _SOP_PG_LEARNING_RATES):
        var opt = a.integer(0, "optimizer", 1)
        var oi = s[]._opt_index(opt)
        if query == _SOP_STEP:
            s[].step(opt, a.ints(1, "parameter", 1))
            return
        if query == _SOP_SCHEDULER_STEP:
            s[].scheduler_step(opt)
            return
        if query == _SOP_LEARNING_RATE:
            sink.value = Float64(s[].learning_rate(opt))
            return
        if query == _SOP_PG_LEARNING_RATES:
            var rates = s[].pg_learning_rates(opt)
            var data = List[UInt8](length=8 * len(rates), fill=0)
            var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
            for k in range(len(rates)):  # driver-loop: over parameter groups
                dst[unsafe_offset=k] = Float64(rates[k])
            sink.put_field(ResultArray("learning_rates", 1, 1, len(rates), 0, data^))  # MEMBER_F64
            return
        if query == _SOP_OPTIMIZER_STATE:
            # bindings/nn_pg_pyapi_door.mojo `ops_optimizer_state_pack`: the mapping, as JSON with torch's names
            var snapshot = s[].optimizer_state_value(opt, a.integer(1, "param", 1))
            var doc = JsonDoc()
            var d = json_add_object(doc)
            json_put(doc, d, "step", json_add_int(doc, snapshot.step))
            if snapshot.kind == 3 or snapshot.kind == 4:
                if snapshot.first != 0:
                    json_put(doc, d, "momentum_buffer", json_add_int(doc, snapshot.first))
                if snapshot.second != 0:
                    json_put(doc, d, "square_avg" if snapshot.kind == 3 else "sum", json_add_int(doc, snapshot.second))
                if snapshot.third != 0:
                    json_put(doc, d, "grad_avg", json_add_int(doc, snapshot.third))
            elif snapshot.kind != 0:
                json_put(doc, d, "beta1_power", json_add_float(doc, Float64(snapshot.beta1_power)))
                json_put(doc, d, "beta2_power", json_add_float(doc, Float64(snapshot.beta2_power)))
                if snapshot.kind == 9:
                    json_put(doc, d, "mu_product", json_add_float(doc, Float64(snapshot.mu_product)))
                if snapshot.first != 0:
                    json_put(doc, d, "exp_avg", json_add_int(doc, snapshot.first))
                if snapshot.second != 0:
                    json_put(doc, d, "exp_inf" if snapshot.kind == 8 else "exp_avg_sq", json_add_int(doc,
                             snapshot.second))
            elif snapshot.first != 0:
                json_put(doc, d, "momentum_buffer", json_add_int(doc, snapshot.first))
            sink.put_text("state", _json_text(doc, d))
            return
        # load_optimizer_state (optimizer, param, state): `state` the mapping optimizer_state returns (a DICT of
        # numbers: buffer names -> tensor ids, step, the powers), unpacked as ops_optimizer_state_unpack does
        var kind = s[].opts[oi].cfg.kind
        var found = False
        var step = a.dict_number(2, "step", found)
        if not found:
            raise Error("KeyError: 'step'")
        var first = 0
        var second = 0
        var third = 0
        var beta1 = Float32(1)
        var beta2 = Float32(1)
        var mu = Float32(1)
        if kind == 0:
            var v = a.dict_number(2, "momentum_buffer", found)
            first = Int(v) if found else 0
        elif kind == 3 or kind == 4:
            var v = a.dict_number(2, "momentum_buffer", found)
            first = Int(v) if found else 0
            v = a.dict_number(2, "square_avg" if kind == 3 else "sum", found)
            second = Int(v) if found else 0
            v = a.dict_number(2, "grad_avg", found)
            third = Int(v) if found else 0
        else:
            var v = a.dict_number(2, "exp_avg", found)
            first = Int(v) if found else 0
            v = a.dict_number(2, "exp_inf" if kind == 8 else "exp_avg_sq", found)
            second = Int(v) if found else 0
            v = a.dict_number(2, "beta1_power", found)
            if not found:
                raise Error("KeyError: 'beta1_power'")
            beta1 = Float32(v)
            v = a.dict_number(2, "beta2_power", found)
            if not found:
                raise Error("KeyError: 'beta2_power'")
            beta2 = Float32(v)
            if kind == 9:
                v = a.dict_number(2, "mu_product", found)
                if not found:
                    raise Error("KeyError: 'mu_product'")
                mu = Float32(v)
        if step != step or step != Float64(Int(step)):
            raise Error("TypeError: step must be an integer")
        if Int(step) < 0:
            raise Error("ValueError: step must be >= 0")
        s[].load_optimizer_state(opt, a.integer(1, "param", 1),
                                 OpsOptimizerRestoreRequest(Int(step), first, second, third, beta1, beta2, mu))
        return
    if query == _SOP_MAMBA_BLOCK or query == _SOP_ATTENTION_BLOCK:
        _block_make[E, KIND](s, sid, query, a, arrays, sink)
        return
    if query == _SOP_MAMBA_STEP or query == _SOP_ATTENTION_STEP:
        # ops door:1173: (x, block); the block is the int64 words `mamba_block` / `attention_block` returned
        # (`block`: [weights, state, words, dt_lo bits, dt_hi bits, config...])
        var n = a.count(1)
        if n < 6:
            raise Error("TypeError: the block must be the words mamba_block or attention_block returned")
        var config = List[Int](capacity=n - 5)
        for k in range(5, n):  # small-loop(the block's configuration words: a handful)
            config.append(a.item(1, k, "block", 0))
        var lo = UInt32(a.item(1, 3, "dt_limit", 0))
        var hi = UInt32(a.item(1, 4, "dt_limit", 0))
        sink.put_int(0, "result", session_block_step[E, KIND](
            sid, session_h(a, 0), a.item(1, 0, "weights", 1), a.item(1, 1, "state", 1), a.item(1, 2, "words", 0),
            config, bitcast[DType.float32](lo), bitcast[DType.float32](hi), query == _SOP_ATTENTION_STEP))
        return
    if query == _SOP_LSTM or query == _SOP_GRU or query == _SOP_RNN:
        # ops door:1188. lstm (x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, c_0, lengths, reverse,
        # return_state, *, weight_hr); gru / rnn (x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, lengths, reverse,
        # return_state): the Python signatures (gru / rnn have no c_0)
        var cell = CELL_LSTM if query == _SOP_LSTM else (CELL_GRU if query == _SOP_GRU else CELL_RNN_TANH)
        var lstm = cell == CELL_LSTM
        var h0 = 0 if a.nil(5) else a.integer(5, "h_0", 1)
        var c0 = 0
        var at = 6
        if lstm:
            c0 = 0 if a.nil(6) else a.integer(6, "c_0", 1)
            at = 7
        var lengths = 0 if a.nil(at) else a.integer(at, "lengths", 1)
        var reverse = a.truthy(at + 1)
        var return_state = a.truthy(at + 2)
        if lstm and not a.nil(10):
            var result = session_projected_lstm[E, KIND](sid, a.integer(0, "input", 1), a.integer(1, "weight_ih", 1),
                a.integer(2, "weight_hh", 1), a.integer(3, "bias_ih", 1), a.integer(4, "bias_hh", 1),
                a.integer(10, "weight_hr", 1), h0, c0, lengths, reverse, return_state)
            sink.put_int(0, "output", result[0])
            if return_state:
                var tail = List[Int]()
                for k in range(1, len(result)):  # small-loop(the final states: one or two)
                    tail.append(result[k])
                sink.put_ids("state", tail)
            return
        if not return_state:
            sink.put_int(0, "output", session_rnn[E, KIND](sid, cell, a.integer(0, "input", 1),
                a.integer(1, "weight_ih", 1), a.integer(2, "weight_hh", 1), a.integer(3, "bias_ih", 1),
                a.integer(4, "bias_hh", 1), h0, c0, lengths, reverse))
            return
        var got = session_rnn_state[E, KIND](sid, cell, a.integer(0, "input", 1), a.integer(1, "weight_ih", 1),
            a.integer(2, "weight_hh", 1), a.integer(3, "bias_ih", 1), a.integer(4, "bias_hh", 1), h0, c0, lengths,
            reverse, True)
        sink.put_int(0, "output", got[0])
        var tail = List[Int]()
        tail.append(got[1])
        if lstm:
            tail.append(got[2])
        sink.put_ids("state", tail)
        return
    if query == _SOP_LM_ROWS:
        # (batch_size, eos_token_id=None)
        var eos = List[Int]()
        if not a.nil(1):
            eos = a.ints(1, "eos_token_id", 0)
        sink.put_int(0, "rows", session_lm_rows[E, KIND](sid, a.integer(0, "batch_size", 1), eos))
        return
    if query == _SOP_LM_PICK:
        # (logits, rows, *, pad_token_id, do_sample, temperature, top_k, top_p, seed)
        var seed = List[Int]()
        a.seed_words(7, seed)
        sink.put_int(0, "result", session_lm_pick[E, KIND](sid, a.integer(0, "logits", 1), a.integer(1, "rows", 1),
            a.integer(2, "pad_token_id", 0), a.truthy(3), a.integer(5, "top_k", 0), seed[0], seed[1],
            a.f32(4, "temperature"), a.f32(6, "top_p")))
        return
    if query == _SOP_LM_ALIVE:
        sink.put_int(0, "result", session_lm_alive[E, KIND](sid, a.integer(0, "ids", 1), a.integer(1, "rows", 1)))
        return
    if query == _SOP_CUSTOM_OP:
        # ops door:1236: (forward, backward, *, saved=(), outputs=None)
        var forward = _program_of_handle(a.handle_of(0), "custom_op: forward")
        var backward = _program_of_handle(a.handle_of(1), "custom_op: backward")
        var fp = _program_copy[E](forward, "forward")
        var bp = _program_copy[E](backward, "backward")
        var saved = List[Int]()
        if not a.nil(2):
            saved = a.ints(2, "saved", 0)
        var n_out = len(fp.outs) if a.nil(3) else a.integer(3, "outputs", 1)
        sink.put_int(0, "op", s[].cbw_define(fp^, bp^, saved, n_out))
        return
    if query == _SOP_CUSTOM:
        # (op, *inputs): `inputs` a tensor list (C52)
        sink.put_ids("outputs", s[].cbw_call(a.integer(0, "op", 1), a.ints(1, "input", 1)))
        return
    # lane w877 begin: a public function as a node (autograd/function_node.mojo; docs/plans/SCIENTIFIC_COMPOSITION.md).
    # After every other method's test: no existing method pays a compare for these three.
    if query == _SOP_FUNCTION:
        # (function, positional=None, arguments=None, inputs=None, *arrays): the function's path, a class's or an
        # estimator's member's, its arguments as its reference takes them, by position and by name (each a TREE value, or its
        # JSON text), the tensors a C caller names in them by {"@input": i}, and the arrays of the caller's own that they
        # name by their place. autograd/function_bind.mojo binds them by the signature, straight into the node's
        # words. (Deleted, lane w885: the arguments' JSON document and its text, made and copied at each call.) One
        # OPS_FUNCTION operation (logged by an inference session, so a capture holds it), then one OPS_FUNCTION_OUTPUT per
        # further output of the answer
        if not a.is_text(0):
            raise Error("TypeError: Session.function: function must be a str, the function's path (for example "
                        + "'signal.sosfilt')")
        slot[].hs.clear()
        slot[].fs.clear()
        var listed = List[Int]()
        if not a.nil(3):
            listed = a.ints(3, "input", 1)
        var asked = _Asked(a.text(0), a.value(1), a.value(2), listed^)
        # lane w907: a class (its name starts with a capital, or is make_pipeline's kind), an estimator's member, and any
        # function of a session that holds an estimator, which may be given it. A session with none pays the byte's test
        var made = String("")
        # audit w1106a: whether this path is a method of an estimator over others (the signature's word, decided at the
        # path's first call in a session that records): read inside the estimators' own branch below, with the path
        var composing = False
        # lane w1249: the path makes an explainer of any model in a session that records, or (`composing`) asks one for its values
        var explainer = False
        var head = asked.name.as_bytes()[0] if asked.name.byte_length() > 0 else UInt8(0)
        if (slot[].fitted or (head >= UInt8(65) and head <= UInt8(90)) or head == UInt8(95)
                or asked.name.startswith("make_")):
            var path = _signed(s, asked.name, composing)
            if path != PATH_FUNCTION:
                slot[].fitted = True  # (SessionSlot: a Program's word, no Session read it: this one holds estimators)
            _estimator_asked(s, path, asked)
            if path == PATH_CLASS:
                made = s[].fnn.signatures[asked.name].kwds_class.copy()
                explainer = explained_class(asked.name) and s[].tape.is_recording()
            elif composing:
                explainer = asked.name.endswith("Explainer.shap_values")
        # lane w1249: the functions that fit and score an estimator fold by fold ("model_selection."), taken apart as its nodes; a
        # function of a module that begins with another letter tests one byte
        var folded = head == UInt8(109) and folds_function(asked.name) and s[].tape.is_recording()
        # (moved out of `asked`, nothing copied)
        var name = String("")
        swap(name, asked.name)
        listed = List[Int]()
        swap(listed, asked.listed)
        var positional = _nothing()
        swap(positional, asked.positional)
        var arguments = _nothing()
        swap(arguments, asked.arguments)
        var words = s[].fnn.bind(name, positional^, arguments^, listed^, FnBlock(arrays.arrays, arrays.count,
                                 arrays.ranks, arrays.shapes, arrays.dtypes), slot[].hs)
        # lane w1250: a function over an estimator that is taken apart as its nodes: decided when its signature was read
        # (autograd/function_bind.mojo `fn_composed_word`), one word a call; a session that records nothing takes none apart
        # (`member_composed`)
        composing = composing or s[].fnn.composes
        var first = s[].op(OPS_FUNCTION, slot[].hs, words, slot[].fs)
        # the answer's tensors, their names beside them, and how many of them it unpacks into: a language gives the
        # tensor itself for one, a tuple with names for several; the class of each that is an estimator, and which one the
        # estimator that was called is from here on
        var names = List[String]()
        var classes = List[String]()
        var leading = 1
        var now = 0
        var outs = s[].function_outputs(first, name, names, leading, classes, now)
        if composing:
            # lane w1106, audit w1106a: for an estimator over others, a tensor that holds the call's own values and its
            # members' gradients, in the place of the call's own: the names, the classes and the warnings are the call's.
            # Every other call tests this one local word (lane w1106 called the module, which scanned its table, at every
            # call of a session that holds estimators)
            var composed: Int
            if explainer:
                composed = explained_composed(s, name, slot[].hs, words, first)
            else:
                composed = member_composed(s, name, slot[].hs, words, first, outs, now)
            if composed != first:
                for k in range(len(outs)):  # small-loop(the answer's tensors: one)
                    if outs[k] == first:
                        outs[k] = composed
        elif explainer:
            explained_made(s, slot[].hs, words, first)
        if folded:
            folds_composed(s, name, slot[].hs, words, names, outs)
        if made.byte_length() > 0:  # (make_pipeline answers a Pipeline)
            for k in range(len(classes)):  # small-loop(the answer's tensors: one)
                if classes[k] == name:
                    classes[k] = made.copy()
        if len(asked.order) > 0:
            _in_reference_order(asked.order, leading, outs, names, classes)
        sink.put_ids("outputs", outs)
        sink.put_field(field_text("names", names))
        sink.put_int(2, "leading", leading)
        sink.put_field(field_text("classes", classes))
        sink.put_int(4, "state", now)
        # the function's own warnings are this call's (the RESULT's reserved fields, as a function call answers them):
        # a GPU library's "ran on the CPU for this GPU request" (core/host_ran.mojo) among them, never dropped
        var texts = List[String]()
        var categories = List[Int]()
        s[].function_notices(first, texts, categories)
        if len(texts) > 0:
            var noticed = List[ResultArray]()
            result_notices_append(noticed, texts, categories)
            for k in range(len(noticed)):  # small-loop(the two reserved fields)
                sink.put_field(noticed[k].copy())
        return
    if query == _SOP_FUNCTION_VALUE:
        # (h): the words of a function node's output in the function's own width (float64, int64, complex128, ...), the
        # field the session keeps beside the tensor; any other tensor's float32 words, as numpy(h)
        # The tensor that stands for texts (feature_names_in_, the labels of a fit on texts; lane w907) answers them
        if _texts_beside(s, session_h(a, 0), sink):
            return
        var held = False
        var field = s[].function_value(session_h(a, 0), held)
        if held:
            sink.put_field(field^)
        else:
            _download_into(s[], session_h(a, 0), False, sink)
        return
    if query == _SOP_FUNCTION_REPORT:
        # (fields=None): what each function node of the current graph did, as JSON: where it ran, how each input reached
        # it, how each output became a tensor, and the transfers, counted where the bytes moved. `fields`: the members
        # to answer (None: every one)
        var wanted = List[String]()
        if not a.nil(0):
            var given = a.value(0)
            if len(given.texts) > 0:
                wanted = given.texts.copy()
            elif given.kind == SCHEMA_VALUE_TEXT:
                wanted.append(given.text.copy())
            else:
                raise Error("TypeError: Session.function_report: fields must be a list of str (the members to answer) "
                            + "or None")
        var doc = JsonDoc()
        var rows = json_add_array(doc)
        # lane w1284: "total" among the fields: one row, the whole session's count, in place of a row a call. It holds what no list can: the
        # calls of a derivative rule's programs, whose records end with the program
        for k in range(len(wanted)):  # small-loop(the members asked: a few)
            if wanted[k] != "total":
                continue
            var whole = json_add_object(doc)
            json_put(doc, whole, "function", json_add_string(doc, String("*")))
            json_put(doc, whole, "uploads", json_add_int(doc, s[].function_copies(False)))
            json_put(doc, whole, "downloads", json_add_int(doc, s[].function_copies(True)))
            json_push(doc, rows, whole)
            sink.put_text("report", _json_text(doc, rows))
            return
        var shown = s[].function_records()  # (in call order; the reads of the lazy outputs counted)
        for i in range(len(shown)):  # driver-loop: over the graph's function nodes
            var j = shown[i]
            var row = json_add_object(doc)
            if _fn_wanted(wanted, "function"):
                json_put(doc, row, "function", json_add_string(doc, s[].fnn.records[j].name))
            if _fn_wanted(wanted, "ran"):
                var ran = String("gpu") if s[].fnn.records[j].ran_gpu else String("cpu")
                json_put(doc, row, "ran", json_add_string(doc, ran))
            if _fn_wanted(wanted, "why"):
                json_put(doc, row, "why", json_add_string(doc, s[].fnn.records[j].why))
            if _fn_wanted(wanted, "copies"):
                json_put(doc, row, "copies", json_add_int(doc, s[].fnn.records[j].copies))
            if _fn_wanted(wanted, "uploads"):
                json_put(doc, row, "uploads", json_add_int(doc, s[].fnn.records[j].uploads))
            if _fn_wanted(wanted, "downloads"):
                json_put(doc, row, "downloads", json_add_int(doc, s[].fnn.records[j].downloads))
            if not (_fn_wanted(wanted, "inputs") or _fn_wanted(wanted, "outputs") or _fn_wanted(wanted, "notices")):
                json_push(doc, rows, row)
                continue
            var ins = json_add_array(doc)
            for k in range(len(s[].fnn.records[j].in_names)):  # small-loop(one node's array arguments)
                var one = json_add_object(doc)
                var kind = s[].fnn.records[j].in_kinds[k]
                json_put(doc, one, "name", json_add_string(doc, s[].fnn.records[j].in_names[k]))
                json_put(doc, one, "from", json_add_string(doc, String("field") if kind == FN_IN_FIELD else (
                    String("tensor") if kind == FN_IN_TENSOR else String("download"))))
                json_push(doc, ins, one)
            if _fn_wanted(wanted, "inputs"):
                json_put(doc, row, "inputs", ins)
            var outs = json_add_array(doc)
            for k in range(len(s[].fnn.records[j].out_names)):  # small-loop(one node's visible outputs)
                var one = json_add_object(doc)
                var kind = s[].fnn.records[j].out_kinds[k]
                json_put(doc, one, "name", json_add_string(doc, s[].fnn.records[j].out_names[k]))
                json_put(doc, one, "as", json_add_string(doc, String("alias") if kind == FN_OUT_ALIAS else (
                    String("upload") if kind == FN_OUT_UPLOAD else (
                        String("cast") if kind == FN_OUT_CAST else (
                            String("field") if kind == FN_OUT_FIELD else String("none"))))))
                json_put(doc, one, "dtype", json_add_int(doc, s[].fnn.records[j].out_dtypes[k]))
                json_put(doc, one, "text", json_add_string(doc, s[].fnn.records[j].out_texts[k]))
                json_push(doc, outs, one)
            if _fn_wanted(wanted, "outputs"):
                json_put(doc, row, "outputs", outs)
            var notices = json_add_array(doc)
            for k in range(len(s[].fnn.records[j].notices)):  # small-loop(one call's warnings)
                json_push(doc, notices, json_add_string(doc, s[].fnn.records[j].notices[k]))
            if _fn_wanted(wanted, "notices"):
                json_put(doc, row, "notices", notices)
            json_push(doc, rows, row)
        sink.put_text("report", _json_text(doc, rows))
        return
    # lane w877 end
    raise Error("NotImplementedError: mojolearn core: Session method number " + String(query)
        + " is not offered through the C functions; call one of the Session methods the library's manifest lists")


def _fn_wanted(wanted: List[String], name: String) -> Bool:
    """Whether Session.function_report answers member `name`: every member when no list was given (lane w877)."""
    if len(wanted) == 0:
        return True
    for k in range(len(wanted)):  # small-loop(the members asked: a few)
        if wanted[k] == name:
            return True
    return False


def _program_copy[E: Exec & Movable & Deinitable](program: _SlotPtr, which: String) raises -> OpsProgram:
    """`_cbw_program` (ops door:610): the description of a Program of a live session of this column."""
    var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(program[].owner))
    if owner[].addr == 0:
        raise Error("ValueError: custom_op: the session that captured the " + which + " program is closed")
    var o = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=owner[].addr)
    # lane w1098: the custom operation may outlive that session, so the states it rebuilt from a file go along by value
    return program_carried(o[].program(program[].pid), String("custom_op"))


def _block_make[E: Exec & Movable & Deinitable, KIND: Int](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], sid: Int, query: Int, a: SessionArgs,
    arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """ops door:1031: mamba_block (weights, *, version, batch_size, dt_limit, requires_grad) / attention_block
    (weights, *, n_heads, max_positions, batch_size, n_kv_heads, window, requires_grad, rope_theta, rope_scaling,
    rope_dim, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm, attn_softcap). The weight
    arrays are the array block (`weights`, variadic: C54); the finals are the keyword parameters in the Python
    signature's order. PACK: the block as int64 words [weights, state, words, dt_lo bits, dt_hi bits, step code,
    the op's integers] (RESULT `block`), the form `mamba_step` / `attention_step` take back; `rope_scaling` None or
    a JSON object text ({"type" or "rope_type", "factor", ...}: the dict Python takes)."""
    var pieces = arrays.count
    if pieces < 1:
        raise Error("ValueError: block weights must hold the block's weight arrays")
    var srcs = List[CastIn](capacity=pieces)
    for k in range(pieces):  # driver-loop: over the block's weight arrays (model structure)
        srcs.append(arrays.input(k, "block weights", False)[0])
    var block_code = OPS_ATTN_STEP
    var block_ints = List[Int]()
    var dt_lo = Float32(0)
    var dt_hi = Float32(0)
    var trainable = False
    if query == _SOP_MAMBA_BLOCK:
        block_code = session_mamba_code(a.integer(0, "version", 1))
        block_ints = [a.integer(1, "batch_size", 1), srcs[0].count()]
        var text = String("TypeError: dt_limit must be a native real scalar without conversion hooks")
        if a.nil(2):
            # the default dt_limit=(0.0, float("inf")) (ops.py:862; a JSON default cannot hold inf)
            dt_lo = Float32(0)
            dt_hi = Float32(1.0) / Float32(0.0)  # float32 +inf (autograd/ops_frontend_impl.mojo clip_high_unbounded)
        else:
            dt_lo = Float32(a.real_item(2, 0, text))
            dt_hi = Float32(a.real_item(2, 1, text))
        trainable = a.truthy(3)
    else:
        if pieces < SESSION_ATTENTION_MIN_PIECES:
            raise Error("ValueError: attention_block takes at least " + String(SESSION_ATTENTION_MIN_PIECES)
                        + " weight arrays, got " + String(pieces))
        var heads = a.integer(0, "n_heads", 1)
        block_ints = session_attention_ints(a.integer(2, "batch_size", 1), srcs[0].count(), heads,
            heads if a.nil(3) else a.integer(3, "n_kv_heads", 1), srcs[SESSION_ATTENTION_GATE].count(),
            a.integer(1, "max_positions", 1), a.integer(4, "window", 0))
        trainable = a.truthy(5)
        var scaling_kind = String("")
        var scaling_factor = Float32(1)
        var scaling_low = Float32(1)
        var scaling_high = Float32(4)
        var scaling_original = 8192
        var stretched = RopeScaling(0)
        if not a.nil(7):
            # (lane w1088: Python's dict comes as a TREE, which was refused as no dict; the JSON object text is still read)
            var scaling = rope_scaling_dict(a.value(7))
            scaling_kind = rope_scaling_type(scaling)
            stretched = rope_scaling_stretched(scaling_kind, scaling)
            if stretched.kind == 0:
                scaling_factor = Float32(rope_scaling_number(scaling, "factor", "rope_scaling factor"))
            if scaling_kind == "llama3":
                scaling_low = Float32(rope_scaling_number(scaling, "low_freq_factor", "low_freq_factor"))
                scaling_high = Float32(rope_scaling_number(scaling, "high_freq_factor", "high_freq_factor"))
                scaling_original = rope_scaling_whole(scaling, "original_max_position_embeddings")
        var option_words = session_attention_option_words(
            block_ints[4], block_ints[6], a.word(11), a.word(14), a.f32(6, "rope_theta"),
            scaling_kind, scaling_factor, scaling_low, scaling_high, scaling_original,
            0 if a.nil(8) else a.integer(8, "rope_dim", 1), a.truthy(9), a.truthy(10),
            a.f32(12, "norm_eps"), a.truthy(13), a.truthy(15), a.truthy(16),
            Float32(0) if a.nil(17) else a.f32(17, "attn_softcap"), stretched)
        _append(block_ints, option_words)
    var made = session_block_create[E, KIND](sid, block_code, block_ints, srcs, trainable)
    var words = List[Int64](capacity=6 + len(block_ints))
    words.append(Int64(made[0]))
    words.append(Int64(made[1]))
    words.append(Int64(made[2]))
    words.append(Int64(Int(bitcast[DType.uint32](dt_lo))))
    words.append(Int64(Int(bitcast[DType.uint32](dt_hi))))
    words.append(Int64(block_code))
    for k in range(len(block_ints)):  # small-loop(the block's integers: a handful)
        words.append(Int64(block_ints[k]))
    sink.put_int64s("block", words, 1)


# (a Program's methods: autograd/session_program_member.mojo and autograd/session_fit_member.mojo)


# ---------------------------------------------------------------- BatchSource


def _reposition(slot: _SlotPtr, epoch: Int, consumed: Int):
    """A position set from outside a fit: the opened source dropped, rebuilt once at the next fit."""
    _source_drop(slot)
    slot[].spec.epoch = epoch
    slot[].spec.consumed = consumed


# lane wire-core2: `batch_source_new_hook` moved, unchanged, to autograd/batch_source_schema.mojo (a leaf of the schema
# table: the table imports every hook, and this module imports the table, which made a module cycle)


def _source_new(params: Int, count: Int) raises -> SessionSlot:
    """A BatchSource from its NEW words (`batch_source_words_hook`): opened once (every header and offset table
    checked, the fingerprint taken) and closed, as the door's `_open`."""
    var w = _F64P(unsafe_from_address=params)
    if count < 9:
        raise Error("RuntimeError: mojolearn core: a BatchSource takes at least 9 NEW words, got " + String(count))
    var spec = BatchSourceSpec()
    spec.batch = Int(w[unsafe_offset=1])
    spec.shuffle = w[unsafe_offset=2] != 0.0
    spec.seed = (UInt64(Int(w[unsafe_offset=4])) << 32) | UInt64(Int(w[unsafe_offset=3]))
    spec.bucket = Int(w[unsafe_offset=5])
    spec.target = Int(w[unsafe_offset=6])
    var n_inputs = Int(w[unsafe_offset=7])
    for k in range(n_inputs):  # small-loop(the source's input fields)
        spec.inputs.append(Int(w[unsafe_offset=8 + k]))
    var at = 8 + n_inputs
    var path_count = Int(w[unsafe_offset=at])
    spec.path = member_words_take_text(params, at + 1, path_count)
    var src = batch_source_open(spec.copy())
    src.close()
    var slot = SessionSlot()
    slot.kind = SESSION_KIND_BATCH_SOURCE
    spec.fingerprint = src.fingerprint
    spec.sealed = src.sealed
    slot.spec = spec^
    slot.n_records = src.n
    slot.n_batches = src.n_batches
    slot.n_features = src.width
    slot.max_length = src.max_len
    slot.target_width = src.twidth
    return slot^


def _state_u64(text: String, field: String) raises -> UInt64:
    """A BatchSource state's unsigned 64-bit word (its decimal text, core/seed_u64.mojo `seed_u64_parse`), refused in
    the load's words when it is no such number. Once per load_state_dict."""
    var code = SEED_TEXT_OK
    var value = seed_u64_parse(text, code)
    if code != SEED_TEXT_OK:
        raise Error("ValueError: BatchSource.load_state_dict: the state's " + field
                    + " is not an unsigned 64-bit decimal: '" + text + "'")
    return value


def _source_method(slot: _SlotPtr, query: Int, a: SessionArgs, mut sink: SessionSink) raises:
    """BatchSource.state_dict / load_state_dict / next_records (bindings/batch_source_pyapi_door.mojo); the state
    dict travels as JSON text (its values include texts and a tuple of names: no C DICT holds them)."""
    if query == SESSION_Q_SOURCE_STATE_DICT:
        var doc = JsonDoc()
        var d = json_add_object(doc)
        json_put(doc, d, "format", json_add_string(doc, BATCH_SOURCE_FORMAT))
        json_put(doc, d, "epoch", json_add_int(doc, slot[].spec.epoch))
        json_put(doc, d, "consumed", json_add_int(doc, slot[].spec.consumed))
        json_put(doc, d, "fingerprint", json_add_string(doc, String(slot[].spec.fingerprint)))
        json_put(doc, d, "seed", json_add_string(doc, String(slot[].spec.seed)))
        json_put(doc, d, "batch_size", json_add_int(doc, slot[].spec.batch))
        json_put(doc, d, "bucket_batches", json_add_int(doc, slot[].spec.bucket))
        json_put(doc, d, "shuffle", json_add_bool(doc, slot[].spec.shuffle))
        var names = json_add_array(doc)
        for k in range(len(slot[].spec.inputs)):  # small-loop(inputs: the source's input fields)
            json_push(doc, names, json_add_string(doc, batch_source_field_name(slot[].spec.inputs[k])))
        json_put(doc, d, "inputs", names)
        if slot[].spec.target != 0:
            json_put(doc, d, "target", json_add_string(doc, batch_source_field_name(slot[].spec.target)))
        else:
            json_put(doc, d, "target", json_add_null(doc))
        json_put(doc, d, "sealed", json_add_bool(doc, slot[].spec.sealed))
        sink.put_text("state", _json_text(doc, d))
        return
    if query == SESSION_Q_SOURCE_LOAD_STATE_DICT:
        if not a.is_text(0):
            raise Error("TypeError: BatchSource.load_state_dict takes the dict state_dict returns")
        var raw = List[UInt8]()
        var bytes = a.text(0).as_bytes()
        for j in range(len(bytes)):  # small-loop(the bytes of one small JSON object)
            raw.append(bytes[j])
        var doc = JsonDoc()
        var root = json_parse(doc, raw)
        if json_kind(doc, root) != JSON_OBJECT or json_count(doc, root) != 11:
            raise Error("TypeError: BatchSource.load_state_dict takes the dict state_dict returns")
        var fmt = json_member(doc, root, "format")
        if fmt < 0 or json_kind(doc, fmt) != JSON_STRING or json_string(doc, fmt) != BATCH_SOURCE_FORMAT:
            raise Error("ValueError: BatchSource.load_state_dict: the state's format words are not '"
                        + BATCH_SOURCE_FORMAT + "'")
        var part = ProgramTrainingSource()
        part.present = True
        part.epoch = _json_int(doc, root, "epoch", 0)
        part.consumed = _json_int(doc, root, "consumed", 0)
        # lane nf-pa: the two words are unsigned 64-bit decimals (state_dict writes String(UInt64)); `atol` refused every
        # one of 2**63 or more ("too large to store in Int", box run 0083 parity_a program rows 13, 15-17): the ONE
        # unsigned reader, core/seed_u64.mojo
        part.fingerprint = _state_u64(json_string(doc, json_member(doc, root, "fingerprint")), "fingerprint")
        part.seed = _state_u64(json_string(doc, json_member(doc, root, "seed")), "seed")
        part.batch = _json_int(doc, root, "batch_size", 1)
        part.bucket = _json_int(doc, root, "bucket_batches", 1)
        part.shuffle = json_truthy(doc, json_member(doc, root, "shuffle"))
        var names = json_member(doc, root, "inputs")
        if names < 0 or json_kind(doc, names) != JSON_ARRAY or json_count(doc, names) < 1 or json_count(
                doc, names) > 64:
            raise Error("TypeError: BatchSource.load_state_dict: the state's inputs must be a tuple of field names")
        for k in range(json_count(doc, names)):  # small-loop(names: the saved input fields)
            var item = json_item(doc, names, k)
            if json_kind(doc, item) != JSON_STRING:
                raise Error("TypeError: BatchSource.load_state_dict: a field name must be a str")
            part.inputs.append(batch_source_field(json_string(doc, item)))
        var saved_target = json_member(doc, root, "target")
        if saved_target >= 0 and json_kind(doc, saved_target) != JSON_NULL:
            if json_kind(doc, saved_target) != JSON_STRING or batch_source_field(
                    json_string(doc, saved_target)) != BS_FIELD_TARGETS:
                raise Error("ValueError: BatchSource.load_state_dict: the state's target must be 'targets' or None")
            part.target = BS_FIELD_TARGETS
        if not json_truthy(doc, json_member(doc, root, "sealed")):
            raise Error("ValueError: BatchSource.load_state_dict: the state was taken on shards whose index records no "
                        + "content digest; a position is bound to sealed shards (BatchSource.seal(path))")
        if part.consumed > slot[].n_batches:
            raise Error("ValueError: BatchSource.load_state_dict: consumed is past the epoch's batches")
        _need_sealed(slot[].spec, "BatchSource.load_state_dict")
        program_training_source_refuse(batch_source_part_of(slot[].spec), part, "BatchSource.load_state_dict")
        _reposition(slot, part.epoch, part.consumed)
        return
    if query == SESSION_Q_SOURCE_NEXT_RECORDS:
        var src = batch_source_open(slot[].spec.copy())
        var at = src.pending()
        var ids = src.records(at[0], at[1])
        src.close()
        sink.put_ids("records", ids)
        return
    raise Error("NotImplementedError: mojolearn core: BatchSource method of query " + String(query))


def _json_int(doc: JsonDoc, root: Int, key: String, low: Int) raises -> Int:
    var node = json_member(doc, root, key)
    if node < 0:
        raise Error("KeyError: '" + key + "'")
    if json_kind(doc, node) != JSON_NUMBER:
        raise Error("TypeError: BatchSource: " + key + " must be an integer")
    var v = json_number_int(doc, node)
    if v < low:
        raise Error("ValueError: BatchSource: " + key + " must be >= " + String(low))
    return v


def batch_source_seal_path(path: String) raises -> Int:
    """`BatchSource.seal(path)` (a classmethod: no state): the digests written once; returns what Python returns."""
    return batch_source_seal(path)


# ---------------------------------------------------------------- lane nn1b: GraphIR and the attribute exports


def _program_state_export[E: Exec & Movable & Deinitable](slot: _SlotPtr, call: _CallPtr) raises:
    """rt4r2-rest (2026-12-08): a program state's by-name block (autograd/owned_program_member.mojo, the section note
    "the fitted state's export blocks"): the graph its run executes and the parameters it runs and fits with, so the
    core's digest_ sees them. A Program / ImportedProgram: its graph words viewed in place in its session's program
    table (the parameter-group door's `ref s[].programs[...]` form, SESSION_Q_PROGRAM_DESCRIBE), parameter i downloaded
    by the session's `download` (the `numpy(h)` call, `_download_into`) into this slot's buffer i, once per item read.
    A DistributedProgram / PartitionedProgram: the owned part's owned_export (its `state` call's gather, once per state
    change). A freed or closed program, a closed session or a program without parameters answers AttributeError (the
    digest skips it). Once per attribute read; never on run / fit / step."""
    var block = call[].block
    var kind = slot[].kind
    if kind == OWNED_KIND_DISTRIBUTED or kind == OWNED_KIND_PARTITIONED:
        session_part_call(call[].route.fourth, SESSION_OWNED_EXPORT, call, slot)  # into call[].dst; a closed one refused
        return
    if (block >= PROGRAM_BLOCK_TENSORS and (block - PROGRAM_BLOCK_TENSORS) % 3 != 0) or (
            not program_graph_block(block) and block != MEMBER_BLOCK_SCALARS and block < PROGRAM_BLOCK_TENSORS):
        call[].block = -1  # the optimizer words, counters and moments are the owned programs' (none here)
        return
    if slot[].pid == 0:
        raise Error("AttributeError: this " + _class_name(kind) + " was freed: it has no graph or parameters")
    if len(slot[].vmap_steps) > 0:
        raise Error("AttributeError: this " + _class_name(kind) + " was mapped by vmap without axis_size: its graph is made "
                    + "for the count of units of each run")
    var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(slot[].owner))
    if owner[].addr == 0:
        raise Error("AttributeError: this " + _class_name(kind) + "'s session is closed: it has no graph or parameters")
    var o = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=owner[].addr)
    var pi = o[]._program_index(slot[].pid)
    if program_graph_block(block):
        call[].dst = program_graph_view(o[].programs[pi], block, slot[].exported.words)
        return
    var n = len(o[].programs[pi].params)
    if n == 0:
        raise Error("AttributeError: '" + _class_name(kind) + "' object has no attribute '_parameters' (the program "
                    + "has no parameters)")
    while len(slot[].exported.tensors) < n:  # driver-loop: over the program's parameters, grown once (a buffer each)
        slot[].exported.tensors.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        slot[].exported.scalars.clear()
        slot[].exported.scalars.append(Float64(n))
        call[].dst = MemberMatrix(Int(slot[].exported.scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
        return
    var i = (block - PROGRAM_BLOCK_TENSORS) // 3
    if i >= n:
        raise Error("IndexError: " + _class_name(kind) + ": no parameter " + String(i))
    var h = o[].programs[pi].params[i]
    var sh = o[].shape_nd(h)
    program_tensor_shape(sh, slot[].exported, i)
    slot[].exported.tensors[i].resize(sh.count(), Float32(0))
    if sh.count() > 0:
        o[].download(h, FP(unsafe_from_address=Int(slot[].exported.tensors[i].unsafe_ptr())))
    call[].dst = program_tensor_view(slot[].exported, i)


def _session_export[E: Exec & Movable & Deinitable](slot: _SlotPtr, call: _CallPtr) raises:
    """MEMBER_OP_EXPORT of an attribute block (the core's attribute reader: core/member_schema_run.mojo
    `schema_attribute_read`): a view of words the slot keeps (`export_words`, the GraphIR texts, the fit's curve),
    valid until the next call on this state. An attribute Python has not set yet is refused in Python's words. Once per
    attribute read."""
    var block = call[].block
    var kind = slot[].kind
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and (
            kind == SESSION_KIND_PROGRAM or kind == SESSION_KIND_IMPORTED or kind == OWNED_KIND_DISTRIBUTED
            or kind == OWNED_KIND_PARTITIONED) and program_export_serves(block):
        # rt4r2-rest: by name only (the index / save walk answers none, as before)
        _program_state_export[E](slot, call)
        return
    if kind == SESSION_KIND_GRAPH and block == SESSION_BLOCK_GRAPH_OPSET:
        slot[].export_words.clear()
        slot[].export_words.append(Int64(slot[].opset))
        call[].dst = MemberMatrix(Int(slot[].export_words.unsafe_ptr()), 1, 1, MEMBER_I64)
        return
    if kind == SESSION_KIND_GRAPH and block >= SESSION_BLOCK_GRAPH_TEXT_FIRST and block <= SESSION_BLOCK_GRAPH_TEXT_LAST:
        ref text = slot[].graph_texts[block - SESSION_BLOCK_GRAPH_TEXT_FIRST]
        call[].dst = MemberMatrix(Int(text.unsafe_ptr()), 1, len(text), MEMBER_U8)
        return
    if kind == SESSION_KIND_BATCH_SOURCE and (block == SESSION_BLOCK_SOURCE_N_RECORDS
                                             or block == SESSION_BLOCK_SOURCE_N_BATCHES):
        slot[].export_words.clear()
        slot[].export_words.append(Int64(slot[].n_records if block == SESSION_BLOCK_SOURCE_N_RECORDS
                                         else slot[].n_batches))
        call[].dst = MemberMatrix(Int(slot[].export_words.unsafe_ptr()), 1, 1, MEMBER_I64)
        return
    if kind == SESSION_KIND_BATCH_SOURCE and block >= SESSION_BLOCK_SOURCE_N_FEATURES and (
            block <= SESSION_BLOCK_SOURCE_SEALED):
        # lane parity-nn: n_features (F), max_length, target_width (W), sealed: the words the opening kept
        var word = slot[].n_features
        if block == SESSION_BLOCK_SOURCE_MAX_LENGTH:
            word = slot[].max_length
        elif block == SESSION_BLOCK_SOURCE_TARGET_WIDTH:
            word = slot[].target_width
        elif block == SESSION_BLOCK_SOURCE_SEALED:
            word = 1 if slot[].spec.sealed else 0
        slot[].export_words.clear()
        slot[].export_words.append(Int64(word))
        call[].dst = MemberMatrix(Int(slot[].export_words.unsafe_ptr()), 1, 1, MEMBER_I64)
        return
    if (kind == SESSION_KIND_PROGRAM or kind == SESSION_KIND_IMPORTED) and (
            block == SESSION_BLOCK_PROGRAM_LOSS_CURVE or block == SESSION_BLOCK_PROGRAM_N_ITER):
        var name = String("loss_curve_") if block == SESSION_BLOCK_PROGRAM_LOSS_CURVE else String("n_iter_")
        if not slot[].fitted:
            raise Error("AttributeError: '" + _class_name(kind) + "' object has no attribute '" + name + "'")
        if block == SESSION_BLOCK_PROGRAM_N_ITER:
            slot[].export_words.clear()
            slot[].export_words.append(Int64(slot[].n_iter))
            call[].dst = MemberMatrix(Int(slot[].export_words.unsafe_ptr()), 1, 1, MEMBER_I64)
            return
        call[].dst = MemberMatrix(Int(slot[].loss_curve.unsafe_ptr()), 1, len(slot[].loss_curve), MEMBER_F64)
        return
    call[].block = -1  # no such block for this state (the core reads `block` < 0 as "none")


def _graph_method(slot: _SlotPtr, query: Int, a: SessionArgs, mut sink: SessionSink) raises:
    """GraphIR's methods (lane nn1b): `data_bytes(buffer, start, stop)`, the C form of a TensorInfo's `data`
    (autograd/session_graph.mojo): those bytes of the reader's buffer, copied once into a U8 RESULT field `data`."""
    if slot[].kind != SESSION_KIND_GRAPH:
        raise Error("NotImplementedError: mojolearn core: no method of query " + String(query))
    if query != SESSION_Q_GRAPH_DATA_BYTES:
        raise Error("NotImplementedError: mojolearn core: GraphIR has no method of query " + String(query))
    if slot[].reader == 0:
        raise Error("ValueError: this GraphIR's reader is closed")
    var at = graph_data_range(slot[].buffers, slot[].buffer_sizes, a.integer(0, "buffer", 0),
                              a.integer(1, "start", 0), a.integer(2, "stop", 0))
    var data = List[UInt8](length=at[1], fill=UInt8(0))
    if at[1] > 0:
        var src = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at[0])
        for j in range(at[1]):  # parallel-exempt: one copy of the asked bytes (PACK), as Python's bytes(view)
            data[j] = src[unsafe_offset=j]
    sink.put_field(ResultArray(String("data"), MEMBER_U8, 1, at[1], 0, data^))


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   a BatchSource   one part, int64 [the shards' fingerprint, epoch, records consumed]: the position its next fit starts at
#   a Session       its settings while nothing was made in it. One that holds tensors, programs or optimizers is refused in
#                   words: they are words of its device, with their own files (Program.save, save_state)
#   a Program, an ImportedProgram   (lane w1098a) by value, four parts: the bytes Program.save writes (its parameters as they
#                   are now, the estimators and programs its nodes call), int64 [a fit ran, its epochs, n, the n marks of the
#                   outputs declared int32, the declared ranks], the fit's loss curve, the declared names and types (UTF-8
#                   JSON; empty for a Program). The load gives it a session of its own, closed with it, as import_model does
#   a DistributedProgram, a PartitionedProgram, a GraphIR   refused in words: each lives in the workers or the reader that
#                   made it and has a file of its own

comptime _PROGRAM_PARTS = 4
#: how many loads may stand inside one another (a Program whose nodes call a Program ..), counted by the levels of the process
#: lock, which every load takes once more (core/process_lock.mojo): a file nested deeper is refused before the stack grows with it
comptime _PROGRAM_NEST_MAX = 32


def _export_program[E: Exec & Movable & Deinitable, KIND: Int](slot: _SlotPtr, call: _CallPtr) raises:
    """A Program's or an ImportedProgram's saved parts (the table above). Part 0 downloads its parameters, once a save."""
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].graph_texts.clear()
        slot[].export_words.clear()
        return
    var owner = _owner_slot(slot)  # (a freed one, or one whose session is closed, is refused in words)
    _sized_alone(slot, "saving a Program's state")
    if slot[].array_at.present:
        raise Error("TypeError: cannot save the state of a " + _class_name(slot[].kind) + " loaded inside an epoch of a fit, "
            + "whose place in that epoch only a training checkpoint holds: write it with save_training(path)")
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1
        return
    call[].out_cols = _PROGRAM_PARTS
    var part = saved_part(call[])
    if part == 0:
        slot[].graph_texts.clear()
        slot[].graph_texts.append(ops_program_bytes[E, KIND](owner[].sid, slot[].pid))
        slot[].graph_texts.append(List[UInt8](slot[].io.as_bytes()))
        slot[].export_words.clear()
        slot[].export_words.append(Int64(1 if slot[].fitted else 0))
        slot[].export_words.append(Int64(slot[].n_iter))
        slot[].export_words.append(Int64(len(slot[].ints)))
        for k in range(len(slot[].ints)):  # small-loop(the program's outputs)
            slot[].export_words.append(Int64(slot[].ints[k]))
        for k in range(len(slot[].hs)):  # small-loop(the program's inputs and outputs)
            slot[].export_words.append(Int64(slot[].hs[k]))
        call[].dst = saved_row_u8(slot[].graph_texts[0])
        return
    if part >= _PROGRAM_PARTS or len(slot[].graph_texts) != 2:
        raise saved_part_refused(_class_name(slot[].kind), part, _PROGRAM_PARTS)
    if part == 1:
        call[].dst = saved_row_i64(slot[].export_words)
    elif part == 2:
        call[].dst = walk_view_f64(slot[].loss_curve, 1, len(slot[].loss_curve))
    else:
        call[].dst = saved_row_u8(slot[].graph_texts[1])


def _io_whole(io: List[UInt8], n_in: Int, n_out: Int) raises -> Bool:
    """The declared descriptors name every input and output of the program (autograd/session_program_member.mojo `_io_names`
    reads them unasked). One parse of a few hundred bytes, once per load of an ImportedProgram."""
    var doc = JsonDoc()
    var root = json_parse(doc, io)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    for side in range(2):  # small-loop(the inputs, the outputs)
        var items = json_member(doc, root, "inputs" if side == 0 else "outputs")
        if items < 0 or json_kind(doc, items) != JSON_ARRAY or json_count(doc, items) != (n_in if side == 0 else n_out):
            return False
        for k in range(json_count(doc, items)):  # small-loop(the model's declared inputs or outputs)
            var item = json_item(doc, items, k)
            if json_kind(doc, item) != JSON_ARRAY or json_count(doc, item) < 1 or (
                    json_kind(doc, json_item(doc, item, 0)) != JSON_STRING):
                return False
    return True


def _import_program[E: Exec & Movable & Deinitable, KIND: Int](slot: _SlotPtr, call: _CallPtr) raises:
    """The parts of `_export_program` into the empty state the load made (MEMBER_NEW_BLANK). The last one checks the whole
    and makes the program, in an inference session of its own; a refusal leaves no session."""
    var name = _class_name(slot[].kind)
    var part = saved_part(call[])
    var last = (call[].flags & MEMBER_IMPORT_DONE) != 0
    if slot[].pid != 0 or part < 0 or part >= _PROGRAM_PARTS or last != (part == _PROGRAM_PARTS - 1):
        raise saved_damaged(name, "its parts are not the four of a saved program")
    if part == 0:
        slot[].graph_texts.clear()
        slot[].graph_texts.append(saved_take_u8(call[].x, name, "program"))
        return
    if part == 1:
        slot[].export_words = walk_take_i64(call[].x, name, "words")
        return
    if part == 2:
        slot[].loss_curve = walk_take_f64(call[].x, name, "loss curve")
        return
    if len(slot[].graph_texts) != 1:
        raise saved_damaged(name, "it has no program")
    var io = saved_take_u8(call[].x, name, "names")
    var words = List[Int64]()
    swap(words, slot[].export_words)
    var n = len(words) - 3
    if n < 0 or words[0] < 0 or words[0] > 1 or words[1] < 0 or words[2] < 0 or words[2] > Int64(n):
        raise saved_damaged(name, "its words do not say what they hold")
    var marks = Int(words[2])
    if process_lock_depth(process_lock_at()) > _PROGRAM_NEST_MAX:
        raise Error("ValueError: mojolearn: programs that call programs nest too deeply in the saved " + name + " (at most "
            + String(_PROGRAM_NEST_MAX) + " inside one another)")
    var bytes = List[UInt8]()
    swap(bytes, slot[].graph_texts[0])
    slot[].graph_texts.clear()
    var made = SessionSlot()
    made.kind = SESSION_KIND_SESSION
    made.sid = _open_session(False)
    var sid = made.sid
    var owner = 0
    try:
        var s = ops_session[E, KIND](sid)
        made.addr = Int(s)
        owner = _STORE.mint(made^)
        var pid = ops_load_program_bytes[E, KIND](sid, bytes^, "the saved " + name)
        ref p = s[].programs[s[]._program_index(pid)]
        var n_out = len(p.out_shapes)
        var ranks = n - marks
        var whole = (marks == 0 or marks == n_out) and (ranks == 0 or ranks == p.n_in + n_out)
        for k in range(n if whole else 0):  # small-loop(the program's inputs and outputs)
            whole = whole and words[3 + k] >= 0 and words[3 + k] <= (Int64(1) if k < marks else Int64(8))
        if slot[].kind == SESSION_KIND_IMPORTED:
            whole = whole and _io_whole(io, p.n_in, n_out)
        else:
            whole = whole and n == 0 and len(io) == 0
        if not whole:
            raise saved_damaged(name, "its declared inputs and outputs are not the program's")
        slot[].io = String(from_utf8=Span(io))
        slot[].ints.clear()
        slot[].hs.clear()
        for k in range(n):  # small-loop(the program's inputs and outputs)
            if k < marks:
                slot[].ints.append(Int(words[3 + k]))
            else:
                slot[].hs.append(Int(words[3 + k]))
        slot[].fitted = words[0] != 0
        slot[].n_iter = Int(words[1])
        slot[].owner = owner
        slot[].owns_owner = True
        slot[].pid = pid
    except error:
        try:
            ops_session_close[E, KIND](sid)
        except:
            pass
        if owner != 0:
            try:
                _ = _STORE.release(owner)
            except:
                pass
        raise error^


def _export_saved[E: Exec & Movable & Deinitable, KIND: Int](slot: _SlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
    if kind == SESSION_KIND_PROGRAM or kind == SESSION_KIND_IMPORTED:
        _export_program[E, KIND](slot, call)
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        return
    if kind == SESSION_KIND_BATCH_SOURCE:
        call[].out_cols = 1
        if (call[].flags & MEMBER_SAVED_ASK) == 0:
            slot[].export_words = [bitcast[DType.int64](slot[].spec.fingerprint), Int64(slot[].spec.epoch),
                                   Int64(slot[].spec.consumed)]
            call[].dst = saved_row_i64(slot[].export_words)
        return
    if kind != SESSION_KIND_SESSION:
        raise Error("TypeError: cannot save the state of a " + _class_name(kind) + ": "
            + ("keep the ONNX file it was read from and read it again" if kind == SESSION_KIND_GRAPH else (
               "write it with save(path) and load it into a session with Session.load_distributed or "
               + "Session.load_partitioned")))
    var used = slot[].addr == 0
    if not used:
        ref o = _session_ptr[E](slot)[]
        used = len(o.tensors) > 0 or len(o.programs) > 0 or len(o.opts) > 0
    if used:
        raise Error("TypeError: cannot save the state of a Session that " + ("is closed" if slot[].addr == 0 else
            "holds tensors, programs or optimizers on its device") + ": write a program with Program.save(path) and its "
            + "training state with Session.save_state")
    call[].out_cols = 0


def _import_saved(slot: _SlotPtr, call: _CallPtr) raises:
    """A BatchSource's position into the source the load opened again from its path: only over the same shards."""
    if slot[].kind != SESSION_KIND_BATCH_SOURCE:
        raise saved_damaged(_class_name(slot[].kind), "it holds nothing beside its settings")
    var words = walk_take_i64(call[].x, "BatchSource", "words")
    if len(words) != 3 or saved_part(call[]) != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0 or words[1] < 0 or (
            words[2] < 0 or Int(words[2]) > slot[].n_batches):
        raise saved_damaged("BatchSource", "its position is not one of its batches")
    if bitcast[DType.uint64](words[0]) != slot[].spec.fingerprint:
        raise Error("ValueError: BatchSource: the shards under " + slot[].spec.path + " are not the ones the saved source "
            + "read, so its position in them means nothing: make a new BatchSource")
    _reposition(slot, Int(words[1]), Int(words[2]))


# ---------------------------------------------------------------- the entry


def _session_member[E: Exec & Movable & Deinitable, KIND: Int](operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return MEMBER_CAN_PREDICT | MEMBER_GIL_DOOR
    if operation == MEMBER_OP_NEW:
        var kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0]) if call[].param_count > 0 else 0
        if kind == SESSION_KIND_SESSION:
            # Session(record=False, numeric_mode=None, device=None): word 1 record; the mode and the device are
            # this library's (core/member_route_rule.mojo refused any other before NEW)
            var record = call[].param_count > 1 and _F64P(unsafe_from_address=call[].params)[unsafe_offset=1] != 0.0
            var made = SessionSlot()
            made.kind = SESSION_KIND_SESSION
            made.record = record
            made.sid = _open_session(record)
            made.addr = Int(ops_session[E, KIND](made.sid))
            call[].state = _STORE.mint(made^)
            return 0
        if kind == SESSION_KIND_BATCH_SOURCE:
            call[].state = _STORE.mint(_source_new(call[].params, call[].param_count))
            return 0
        var blank_asked = (call[].flags & MEMBER_NEW_BLANK) != 0
        var program_kind = kind == SESSION_KIND_PROGRAM or kind == SESSION_KIND_IMPORTED
        if blank_asked and program_kind:
            var blank = SessionSlot()  # lane w1098a: an empty one its saved parts fill (`_import_program`)
            blank.kind = kind
            call[].state = _STORE.mint(blank^)
            return 0
        if kind == OWNED_KIND_DISTRIBUTED or kind == OWNED_KIND_PARTITIONED:
            raise Error("TypeError: " + _class_name(kind) + " is not made by its constructor: Program."
                + ("distribute or Session.load_distributed" if kind == OWNED_KIND_DISTRIBUTED else
                   "partition or Session.load_partitioned") + " makes one")
        raise Error("TypeError: " + _class_name(kind) + " is not made by its constructor: "
            + ("Session.capture or Session.load_program makes a Program" if kind == SESSION_KIND_PROGRAM else (
               "mojolearn.import_model makes an ImportedProgram" if kind == SESSION_KIND_IMPORTED else
               "mojolearn.importers.onnx.read makes a GraphIR")))
    if operation == MEMBER_OP_FREE:
        var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if slot[].kind == SESSION_KIND_SESSION and slot[].addr != 0:
            var sid = slot[].sid
            slot[].addr = 0
            try:
                ops_session_close[E, KIND](sid)
            except:
                pass  # a session the caller closed already: nothing to release
        elif (slot[].kind == SESSION_KIND_PROGRAM or slot[].kind == SESSION_KIND_IMPORTED) and (
                slot[].pid != 0 or slot[].owns_owner):
            # (lane w1098a: one its caller freed by `free` closes its own session here too: it stayed open for good)
            try:
                var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(slot[].owner))
                if owner[].addr != 0 and slot[].pid != 0:
                    var o = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=owner[].addr)
                    o[].program_free(slot[].pid)
                    if len(slot[].vmap_steps) > 0:
                        vmap_made_free[E](o, slot)  # lane w1341: the programs made for the counts of units met
                if slot[].owns_owner:
                    # lane nn2b2: import_model's own session goes with its program (the Python object's session
                    # field kept it alive as long, and its finalizer closed it)
                    var sid = owner[].sid
                    if owner[].addr != 0:
                        owner[].addr = 0
                        ops_session_close[E, KIND](sid)
                    _ = _STORE.release(slot[].owner)
            except:
                pass  # the owner was released first (its holders rule keeps it, so only on a misuse)
        elif slot[].kind == SESSION_KIND_BATCH_SOURCE:
            _source_drop(slot)
        elif slot[].kind == SESSION_KIND_GRAPH and slot[].reader != 0:
            # lane nn1b: the adopted reader handle closed with its GraphIR (the Python `_native` owner's close)
            var reader = slot[].reader
            slot[].reader = 0
            try:
                onnx_close(reader)
            except:
                pass  # a handle that is not open is a no-op (onnx_close)
        elif (slot[].kind == OWNED_KIND_DISTRIBUTED or slot[].kind == OWNED_KIND_PARTITIONED) and slot[].pid != 0:
            try:
                session_part_call(call[].route.fourth, SESSION_OWNED_CLOSE, call, slot)
            except:
                pass  # closed by its close() already (the door's close_quiet)
            slot[].pid = 0
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 1
        return 0
    var parts = call[].block >= MEMBER_BLOCK_SAVED and operation == MEMBER_OP_IMPORT  # lane w776: the saved parts
    if operation != MEMBER_OP_EXPORT and not parts and (
            operation != MEMBER_OP_PREDICT or (call[].flags & MEMBER_FAMILY_QUERY) == 0):
        member_unsupported("neural session", operation)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_EXPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved[E, KIND](slot, call)
        else:
            _session_export[E](slot, call)
        return 0
    if parts:
        if slot[].kind == SESSION_KIND_PROGRAM or slot[].kind == SESSION_KIND_IMPORTED:
            _import_program[E, KIND](slot, call)
        else:
            _import_saved(slot, call)
        return 0
    var query = session_call_query(call)
    var kind = slot[].kind
    # the parts of autograd/session_parts.mojo (audit w981a): each reads the call and answers into it itself, one call
    # through the route's held entry where this file made a direct one
    if kind == SESSION_KIND_SESSION:
        # A SESSION'S OPERATION STANDS FIRST (sweep w1086d): it is the call a loop of operations makes, and it reaches
        # `_session_method` after its kind and the three numbers that are a part's (four compares; six before the parts
        # were split off, nine with the parts' tests ahead of it)
        if query == _SOP_PROGRAM_RUN:
            session_part_call(call[].route.second, query, call, slot)
            return 0
        if query == OWNED_Q_LOAD_DISTRIBUTED or query == OWNED_Q_LOAD_PARTITIONED:
            session_part_call(call[].route.fourth, query, call, slot)
            return 0
        var op_values = SessionArgs(call[].values, call[].value_count)
        var op_sink = session_call_sink(call)
        var op_arrays = session_call_arrays(call)
        _session_method[E, KIND](slot, call[].state, query, op_values, op_arrays, op_sink)
        session_call_answer(call, op_sink)
        return 0
    if kind == SESSION_KIND_PROGRAM or kind == SESSION_KIND_IMPORTED:
        if query == SESSION_Q_PROGRAM_FIT or query == SESSION_Q_PROGRAM_FIT_IF:
            session_part_call(call[].route.third, query, call, slot)
        elif query == OWNED_Q_DISTRIBUTE or query == OWNED_Q_PARTITION:
            # lane P1c2: the makes of DistributedProgram / PartitionedProgram
            session_part_call(call[].route.fourth, query, call, slot)
        else:
            session_part_call(call[].route.second, query, call, slot)
        return 0
    if kind == OWNED_KIND_DISTRIBUTED or kind == OWNED_KIND_PARTITIONED:
        session_part_call(call[].route.fourth, query, call, slot)
        return 0
    var a = SessionArgs(call[].values, call[].value_count)
    var sink = session_call_sink(call)
    # (Deleted, audit w683a (AGENTS.md "No duplicates"): ImportedProgram.io (query 2020), the inputs and outputs as a JSON
    # document, a second description of what io_layout (query 2022, SESSION_Q_PROGRAM_IO_LAYOUT) answers as typed rows
    # and TEXT names that every language reads without a JSON parser. Python's `inputs` / `outputs` attributes are built
    # from io_layout (the schema row's python_layout_attributes). The JSON text stays the slot's own (`slot[].io`), read
    # by `_io_names` only.)
    if kind == SESSION_KIND_BATCH_SOURCE:
        _source_method(slot, query, a, sink)
    else:
        _graph_method(slot, query, a, sink)
    session_call_answer(call, sink)
    return 0


def session_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the neural session family (schema `MEMBER_ABI`), on this library's column."""
    try:
        var word: Int
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            word = _session_member[HostExec, OPS_HOST](operation, member_call_from_spans(operation, aa, na, np, nf))
        else:
            word = _session_member[DeviceExec, OPS_DEVICE](operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- ops.gradcheck (a function: core/function_rows_nn1.mojo)


def session_gradcheck[E: Exec & Movable & Deinitable, KIND: Int](
    forward_handle: Int, backward_handle: Int, arrays: SessionArrays, saved: List[Int], saved_given: Bool,
    outputs: Int, expected_handle: Int, eps: Float64, atol: Float64, rtol: Float64, seed: UInt64,
) raises -> GradcheckResult:
    """`mojolearn.ops.gradcheck(forward, backward, inputs, *, saved, outputs, expected, eps, atol, rtol, seed)`
    (bindings/mojolearn/_gradcheck.py:30 and the ops door's `_gradcheck_py`:638): the programs are Program states;
    the check runs in a recording session of this column the function opens and closes (the Python wrapper's
    `Session(record=True)`), the inputs are the array block (one per forward input, of its kind and captured
    rank). The comparison is autograd/nn_gradcheck.mojo's (`gradcheck_inputs`)."""
    var forward = _program_of_handle(forward_handle, "gradcheck: forward")
    var backward = _program_of_handle(backward_handle, "gradcheck: backward")
    var fp = _program_copy[E](forward, "forward")
    var bp = _program_copy[E](backward, "backward")
    var n_out = len(fp.outs) if outputs <= 0 else outputs
    var has_expected = expected_handle != 0
    var ep = OpsProgram()
    if has_expected:
        ep = _program_copy[E](_program_of_handle(expected_handle, "gradcheck: expected"), "expected")
    if arrays.count != fp.n_in:
        raise Error("ValueError: gradcheck: the forward program takes " + String(fp.n_in) + " inputs, got "
                    + String(arrays.count))
    var items = _program_inputs(fp, arrays, 0, arrays.count, True, List[Int]())
    var sid = _open_session(True)
    var s = ops_session[E, KIND](sid)
    try:
        var result = gradcheck_inputs(s[], fp^, bp^, saved, n_out, ep^, has_expected, items, eps, atol, rtol, seed)
        ops_session_close[E, KIND](sid)
        _ = items^
        return result^
    except error:
        ops_session_close[E, KIND](sid)
        raise error^


# ---- the function entry of ops.gradcheck (core/schema/functions/nn_ops.json; core/function_rows_nn1.mojo)

# (its words NN1_GRADCHECK_*: autograd/session_words.mojo, imported at the top)


def _gradcheck_report(result: GradcheckResult) raises -> String:
    """PACK (the ops door's `_gradcheck_pack`): {passed, message, mismatches, entries} as JSON, one object per
    float input in input order (input, shape and, for the finite difference, analytical, numerical, difference,
    tolerance; for an expected rule, difference, tolerance, expected_max, worst), `mismatches` the ones that
    disagree."""
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, "passed", json_add_bool(doc, result.passed))
    json_put(doc, root, "message", json_add_string(doc, result.message))
    var entries = json_add_array(doc)
    var mismatches = json_add_array(doc)
    for k in range(len(result.entries)):  # driver-loop: over the checked inputs (PACK)
        ref e = result.entries[k]
        for copy in range(2):  # small-loop(the entry, then its mismatch copy)
            if copy == 1 and e.agrees:
                break
            var d = json_add_object(doc)
            json_put(doc, d, "input", json_add_int(doc, e.input_index))
            var dims = json_add_array(doc)
            for j in range(e.shape.ndim):  # small-loop(ndim: tensor rank, at most 8)
                json_push(doc, dims, json_add_int(doc, e.shape.d[j]))
            json_put(doc, d, "shape", dims)
            if result.against_expected:
                json_put(doc, d, "expected_max", json_add_float(doc, Float64(e.expected_max)))
                json_put(doc, d, "worst", json_add_int(doc, e.worst))
            else:
                json_put(doc, d, "analytical", json_add_float(doc, Float64(e.analytical)))
                json_put(doc, d, "numerical", json_add_float(doc, Float64(e.numerical)))
            json_put(doc, d, "difference", json_add_float(doc, e.difference))
            json_put(doc, d, "tolerance", json_add_float(doc, e.tolerance))
            json_put(doc, d, "agrees", json_add_bool(doc, e.agrees))
            json_push(doc, mismatches if copy == 1 else entries, d)
    json_put(doc, root, "mismatches", mismatches)
    json_put(doc, root, "entries", entries)
    return _json_text(doc, root)


def nn1_gradcheck_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`mojolearn.ops.gradcheck` (descriptor layout, core/schema/functions/nn_ops.json): addresses [0 the inputs'
    list table (core/function_call.mojo THE ARRAY LIST, `any_rank` items: [address, cols, dtype, shape block]),
    1 the report's bytes (JSON), 2 `saved`'s float64 elements, 3 `passed` (one int64)], ints [0 forward handle,
    1 backward handle, 2 outputs (0: None), 3 expected handle (0: None), 4 seed, 5 saved's count, 6 the report's
    capacity, 7 raise_exception], floats [eps, atol, rtol]; *result the report's byte count. A disagreement with
    raise_exception raises "GradcheckError: <message>" (each adapter raises its own GradcheckError class; the
    mismatches are the report's, returned when raise_exception is False)."""
    try:
        if na != NN1_GRADCHECK_ADDRESSES or np != NN1_GRADCHECK_INTS or nf != NN1_GRADCHECK_FLOATS or not aa or not pp or not ff:
            raise Error("RuntimeError: gradcheck entry: the request layout differs")
        if operation != NN1_GRADCHECK_OP_GRADCHECK:
            raise Error("RuntimeError: unknown gradcheck operation " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _I64P(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        # the inputs' list table: [count, per item address, cols, dtype, shape block address]
        var pointers = List[Int]()
        var ranks = List[Int64]()
        var shapes = List[Int]()
        var dtypes = List[Int64]()
        if a[unsafe_offset=0] != 0:
            var table = _I64P(unsafe_from_address=a[unsafe_offset=0])
            var n = Int(table[unsafe_offset=0])
            for j in range(n):  # small-loop(the forward program's inputs, once per call)
                var block = _I64P(unsafe_from_address=Int(table[unsafe_offset=1 + 4 * j + 3]))
                pointers.append(Int(table[unsafe_offset=1 + 4 * j]))
                dtypes.append(table[unsafe_offset=1 + 4 * j + 2])
                ranks.append(block[unsafe_offset=0])
                shapes.append(Int(table[unsafe_offset=1 + 4 * j + 3]) + 8)
        var arrays = SessionArrays(Int(pointers.unsafe_ptr()), len(pointers), Int(ranks.unsafe_ptr()),
                                   Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()))
        var saved = List[Int]()
        var saved_count = Int(q[unsafe_offset=5])
        if a[unsafe_offset=2] != 0:
            var values = _F64P(unsafe_from_address=a[unsafe_offset=2])
            for j in range(saved_count):  # small-loop(saved: the forward outputs kept for the backward)
                var v = values[unsafe_offset=j]
                if v != v or v != Float64(Int(v)):
                    raise Error("TypeError: saved must be an integer")
                if Int(v) < 0:
                    raise Error("ValueError: saved must be >= 0")
                saved.append(Int(v))
        var eps = f[unsafe_offset=0]
        if not (eps > 0.0):
            raise Error("ValueError: gradcheck: eps must be positive")
        var checked: GradcheckResult
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            checked = session_gradcheck[HostExec, OPS_HOST](Int(q[unsafe_offset=0]), Int(q[unsafe_offset=1]), arrays, saved, a[unsafe_offset=2] != 0,
                Int(q[unsafe_offset=2]), Int(q[unsafe_offset=3]), eps, f[unsafe_offset=1], f[unsafe_offset=2], UInt64(Int(q[unsafe_offset=4])))
        else:
            checked = session_gradcheck[DeviceExec, OPS_DEVICE](Int(q[unsafe_offset=0]), Int(q[unsafe_offset=1]), arrays, saved, a[unsafe_offset=2] != 0,
                Int(q[unsafe_offset=2]), Int(q[unsafe_offset=3]), eps, f[unsafe_offset=1], f[unsafe_offset=2], UInt64(Int(q[unsafe_offset=4])))
        _ = len(pointers)
        _ = len(ranks)
        _ = len(shapes)
        _ = len(dtypes)
        if a[unsafe_offset=3] != 0:
            _I64P(unsafe_from_address=a[unsafe_offset=3])[unsafe_offset=0] = 1 if checked.passed else 0
        var report = _gradcheck_report(checked)
        var count = report.byte_length()
        if a[unsafe_offset=1] != 0:
            if count > Int(q[unsafe_offset=6]):
                raise Error("RuntimeError: gradcheck: the report (" + String(count) + " bytes) exceeds its buffer of "
                    + String(Int(q[unsafe_offset=6])) + " bytes")
            var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=1])
            var bytes = report.as_bytes()
            for j in range(count):  # parallel-exempt: one copy of a short report (PACK)
                dst[unsafe_offset=j] = bytes[j]
        if result:
            _IP(unsafe_from_address=result)[] = count
        if not checked.passed and q[unsafe_offset=7] != 0:
            # (w10-python: the report rides on the refusal as its "report" field, core/refusal_fields.mojo, so every
            # adapter's GradcheckError carries its mismatches, as the old one did; test_gradcheck_error_names_the_input
            # read an empty list. Refusal path only)
            raise Error("GradcheckError: " + checked.message + refusal_field("report", report))
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# (import_model's and importers.onnx.read's states: autograd/session_import_states.mojo)
# (Deleted, audit w683a: `_Q_IMPORTED_IO` 2020, ImportedProgram.io: replaced by io_layout, query 2022.)


# integ2: nn2b2's GraphIR graph() JSON / initializer(index) methods (queries 3000 / 3001) are not kept: one GraphIR
# mechanism, lane nn1b's attribute blocks (opset, inputs, outputs, nodes, initializers, source; built once at
# adoption) and data_bytes(buffer, start, stop) (query 2200). An adapter answers Python's attributes from the blocks.


# ---- the function entry of ops.BatchSource.seal (a classmethod: no state; core/schema/functions/nn_ops.json)

# (its words NN1_SEAL_*: autograd/session_words.mojo, imported at the top)


def nn1_seal_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`BatchSource.seal(path)` (bindings/batch_source_pyapi_door.mojo "seal"): addresses [0 the path's UTF-8
    bytes], ints [0 their count]; *result what the seal returns (autograd/batch_source.mojo `batch_source_seal`)."""
    try:
        if na != 1 or np != 1 or nf != 0 or not aa or not pp:
            raise Error("RuntimeError: seal entry: the request layout differs")
        if operation != NN1_SEAL_OP_SEAL:
            raise Error("RuntimeError: unknown seal operation " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _I64P(unsafe_from_address=pp)
        var path = member_words_take_text(a[unsafe_offset=0], 0, Int(q[unsafe_offset=0]))
        if path.byte_length() == 0:
            raise Error("ValueError: path must be a non-empty path")
        var written = batch_source_seal(path)
        if result:
            _IP(unsafe_from_address=result)[] = written
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- a BatchSource read by another member (lane NN2a2)


def session_batch_source_open(handle: Int, what: String) raises -> Tuple[Int, Int]:
    """(the BatchSource slot's address, the kept opened source's address) of the C state handle `handle` (a
    `source=` value read by another member: Sequential.fit(source=), sequence/sequential_member.mojo; lane NN2a2,
    2026-12-07): resolved through the C state table once per call, then this store; refused in the door's words when
    it names no BatchSource. The opened source is this store's (`_source_open`: reused while it stands at the
    handle's position), so a Program fit and a Sequential fit of one handle continue the same position. Once per
    fit call."""
    var slot = _source_of_handle(handle, what)
    var src = _source_open(slot)
    return (Int(slot), Int(src))


def session_batch_source_moved(slot_address: Int, epoch: Int, consumed: Int):
    """The consumed position a streamed fit of another member reached (the door's `batch_source_position_out`): the
    handle's position words, the kept source standing there already. Once per fit call."""
    var slot = _SlotPtr(unsafe_from_address=slot_address)
    slot[].spec.epoch = epoch
    slot[].spec.consumed = consumed


# ---------------------------------------------------------------- a BatchSource state for another family's fit
# Lane lack-b3 (2026-12-07): the recurrent estimators' fit(source=) / partial_fit(source=, steps=) through the C
# library (sequence/sequence_member.mojo `_fit_c_source`) take a BatchSource STATE (the C handle a `source` keyword
# names, core/schema/sequence.json) as Program.fit(source=) takes it above: the slot's words, its kept opened source
# (`_source_open`: reused while it stands at the slot's position) and the position written back after the fit. The
# Python door's equivalents are bindings/batch_source_pyapi_door.mojo `batch_source_spec`, `batch_source_hold` and
# `batch_source_position_out`. Once per streamed fit: one state-table find and one slot lookup each.


def session_batch_source_spec(handle: Int, what: String) raises -> BatchSourceSpec:
    """The typed words of the BatchSource state `handle` (refused in `what`'s words for any other state)."""
    var slot = _source_of_handle(handle, what)
    return slot[].spec.copy()


def session_batch_source_open_at(handle: Int, what: String, epoch: Int, consumed: Int) raises -> Int:
    """(lane wire-core2: renamed from lane lack-b3's `session_batch_source_open`, which lane NN2a2's two-argument
    form of the same name already is) The address of the BatchSource state's kept opened source, moved to the consumed position (epoch, consumed)
    (a resumed partial_fit's saved position, else the slot's own); the state keeps it alive past the call."""
    var slot = _source_of_handle(handle, what)
    var src = _source_open(slot)
    src[].seek(epoch, consumed)
    return Int(src)


def session_batch_source_position_out(handle: Int, epoch: Int, consumed: Int) raises:
    """A fit's consumed position back on the BatchSource state (its kept source stands there and is kept)."""
    var slot = _source_of_handle(handle, "fit(source=)")
    slot[].spec.epoch = epoch
    slot[].spec.consumed = consumed
