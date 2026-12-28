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
door's frontend code, autograd/autograd_ops_frontend_run.mojo `_SOP_*`, for a Session method; SESSION_Q_* below for
Program and BatchSource methods); its values arrive as the reader's FINALS (`call.values`, grammar C59), its arrays
as the C caller's array block (`call.arrays` ..., C54), its outputs go to the dst block, the RESULT list and
`call.value` (C55; autograd/session_op_admit.mojo `SessionSink`). A "state" output (`capture`, `load_program`,
`load_training`) writes its member handle and kind to `call.out_state` / `call.out_state_kind`: the C library wraps it
into a state of this family and holds the calling session for it (C53 keep; WIRING in the lane's RESULT).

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
images open (sequence/model_host_dispatch.mojo:82, sequence/model_device_dispatch.mojo:147). Only the column's pair
is instantiated (`comptime if`): the CPU library compiles no device call.

SECOND BINARY: the sessions live in autograd/ops_api.mojo's process-wide store (`MojolearnAutogradOpsSessions*V2`,
shared by name with a Python image loaded in the same process); a C session is reached only through this member's
store (the C ABI has no way to name a Python session id), so neither binary ever closes the other's session. This
store (`MojolearnNnSessionMemberStoreV4`) is reached only from the C library.

THE GIL / THREADS: MEMBER_GIL_DOOR: the session is not thread-safe (as in Python): the C library serializes calls
under its process-wide adapter lock (capi/mojolearn_core.h THREADS).

SERIAL BY NATURE: the store's bookkeeping and one call's admission; the operations are the session's.
"""
from std.memory.alloc import unsafe_alloc
from std.sys.info import size_of, CompilationTarget
from std.ffi import c_int, external_call
from std.memory import bitcast
from core.member_abi import (
    MemberCall, member_call_from_spans, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_CAN_PREDICT, MEMBER_GIL_DOOR, MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_I64,
    MEMBER_DTYPE_MASK, member_unsupported, MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_U8, MEMBER_F64, MemberMatrix,
    MEMBER_I32, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE,
)
# lane w776: a source's position saved and restored; every other holder of device words refused in words
from core.member_walk import walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_row_i64, saved_damaged,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from core.refusal_fields import refusal_field
from core.seed_u64 import seed_u64_parse, SEED_TEXT_OK  # lane nf-pa: BatchSource state words of 2**63 or more
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.cluster_member_words import member_words_take_text
from core.result_store import ResultArray
from core.result_store import ResultNesting  # lane core-state (row 13): the dotted RESULT's nesting, from core
from core.cast_in import CastIn
from core.cast_in import CAST_KIND_FLOAT  # lane w451a-audit: a device output's kind (float32 or int32 words)
from core.native_json_value import (
    JsonDoc, json_add_null, json_add_bool, json_add_int, json_add_float, json_add_string, json_add_array,
    json_add_object, json_push, json_put, json_write, json_parse, json_member, json_kind, json_count, json_item,
    json_string, json_truthy, json_number_int, JSON_NULL, JSON_STRING, JSON_ARRAY, JSON_OBJECT, JSON_NUMBER,
)
from sequence.exec_trait import Exec
from sequence.execution_profile import ExecutionProfile  # w31-pa: one writer of the executor profile's JSON
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from autograd.rankn import ShapeN
from autograd.ops_api import (
    OpsSession, ops_session_open, ops_session_close, ops_session, OPS_HOST, OPS_DEVICE,
)
from autograd.program import OpsProgram, PROGRAM_IN_IDS, same_shape, shape_text
# lane w877: a public function as a node of the session (s.fft.rfft(x), function_value, function_report)
from autograd.function_node import (
    OPS_FUNCTION, FN_IN_FIELD, FN_IN_TENSOR, FN_OUT_ALIAS, FN_OUT_UPLOAD, FN_OUT_CAST, FN_OUT_FIELD,
)
from core.fn_entry_kit import field_text  # lane w885: the names of a function's answer
from autograd.function_bind import FnBlock  # lane w897: the arrays of a call in a session
# lane w907: an estimator's call made ready for the binder (`_estimator_asked`)
from autograd.function_args import FN_ARRAY_MARK, FN_INPUT_MARK, FN_STATE_MARK, FN_TABLE_MARK, FN_VALUE_MARK
from autograd.function_bind import (
    FnSignature, PATH_FUNCTION, PATH_CLASS, PATH_MEMBER, fn_tree, fn_named_values, fn_of_estimator, fn_member_signature,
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
from autograd.member_node import MEMBER_FEATURE_NAMES, MEMBER_NEW, MEMBER_TEXTS_OUTPUT, member_state_refusal
from core.result_store import result_at
from core.verify_c import verify_c_member_signature
from autograd.autograd_ops_frontend_run import _SOP_FUNCTION, _SOP_FUNCTION_VALUE, _SOP_FUNCTION_REPORT
from core.result_store import result_notices_append  # lane w877: a function node's warnings on Session.function's answer
from autograd.program_io import ProgramInput, HostArray
from autograd.program_entries import (
    program_execute_prepare, program_execute_run, program_fit_parameters, program_fit_native, program_fit_extras,
    program_fit_source,
)
from autograd.program_runtime import FitExtras
from autograd.amp_scaler import AmpScaler, amp_scaler_at  # lane mixed-precision2: Program.fit(grad_scaler=)
from autograd.autograd_program_run import (
    program_fit_loss_kind, imported_ranks, imported_declared_shape, imported_input_shape,
)
from autograd.autograd_program_control_run import control_state_view
from autograd.program_control import control_prepare, control_run
from autograd.program_control_grad import control_vjp_prepare, control_vjp_forward, control_vjp_finish, control_vjp_abort
from autograd.program_optimize import program_optimize
from autograd.program_device_execution import program_device_execute  # lane forms-c: a run on the caller's device arrays
# lane w683: outputs the core allocates on the device, freed with their RESULT
from core.device_result import device_result_field, device_result_free
from autograd.program_tools import program_op_name
from autograd.program_save import program_save_verified
from autograd.program_training_checkpoint import program_training_save, program_training_load
from autograd.program_training_checkpoint import program_training_save_at, ProgramArrayPosition  # lane driver-gaps
from autograd.program_runtime import ProgramFitPeriod  # lane driver-gaps
from autograd.control_checkpoint import control_save, control_load
from autograd.session_weights_load import session_weights_checkpoint, session_weights_named_arrays
from autograd.import_reader import onnx_close
from autograd.session_graph import graph_blocks_of, graph_data_range
from autograd.model_checkpoint import ops_save_state, ops_load_state, ops_load_program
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
from autograd.session_op_admit import SessionArgs, SessionArrays, SessionSink, session_eager, session_h
from autograd.session_op_admit import session_embedding_refusals, session_take_flat  # lane w642 (N4, N5)
# lane P1c2: DistributedProgram (kind 5) / PartitionedProgram (kind 6); that file imports nothing of this one
from autograd.owned_program_member import (
    OWNED_KIND_DISTRIBUTED, OWNED_KIND_PARTITIONED, OWNED_Q_DISTRIBUTE, OWNED_Q_PARTITION, OWNED_Q_LOAD_DISTRIBUTED,
    OWNED_Q_LOAD_PARTITIONED, OWNED_Q_CLOSE, owned_class_name, owned_open, owned_load, owned_close, owned_method,
)
# rt4r2-rest (2026-12-08): the program states' by-name export blocks (graph words, parameters, optimizer state)
from autograd.owned_program_member import (
    program_export_serves, program_graph_block, program_graph_view, program_tensor_shape,
    program_tensor_view, owned_export, PROGRAM_BLOCK_TENSORS,
)
from core.member_abi import MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_SCALARS
from autograd.program_export_words import ProgramExport  # the defining module (lane untangle-nn)
# lane nn2b2: the parameter-group operations (param_group_optimizer, optimizer_state_dict, load_optimizer_state_dict)
from autograd.nn_pg import pg_admit_key
from sequence.ops import OPT_SGD, OPT_LION, OPT_RMSPROP, OPT_ADAGRAD
from training.param_group_spec import ParamGroupSpec, param_group_read
# lane nn2b2: import_model and importers.onnx.read (their states are this family's kinds 2 and 3; a GraphIR is
# nn1b's adopted reader state, `session_member_graph_adopt`: integ2 kept one GraphIR mechanism)
from autograd.import_lower import OnnxImport, onnx_import, onnx_import_bytes, onnx_import_file
from autograd.import_reader import onnx_read, onnx_buffers
from autograd.import_refusal import import_refusal, onnx_reader_refusal
from core.member_schema_types import (
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST,
)

# the family number and the function tables' words: moved unchanged to the leaf autograd/session_words.mojo (sub-lane
# split-stack-nn: a route row names them without compiling this runtime)
from autograd.session_words import (
    SESSION_FAMILY, NN1_GRADCHECK_ABI, NN1_GRADCHECK_OPERATION_COUNT, NN1_GRADCHECK_OP_GRADCHECK,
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

# The queries of the Program and BatchSource methods (core/schema/nn_session.json), clear of the door's _SOP_* codes
# (1 .. 1439): one number per Python method.
comptime SESSION_Q_PROGRAM_RUN = 2000
comptime SESSION_Q_PROGRAM_INSPECT = 2001
comptime SESSION_Q_PROGRAM_PROFILE = 2002
comptime SESSION_Q_PROGRAM_RUN_IF = 2003
comptime SESSION_Q_PROGRAM_RUN_DYNAMIC = 2004
comptime SESSION_Q_PROGRAM_VJP_IF = 2005
comptime SESSION_Q_PROGRAM_VJP_WHILE = 2006
comptime SESSION_Q_PROGRAM_WHILE_LOOP = 2007
comptime SESSION_Q_PROGRAM_DECODE = 2008
comptime SESSION_Q_PROGRAM_FIT = 2009
comptime SESSION_Q_PROGRAM_FIT_IF = 2010
comptime SESSION_Q_PROGRAM_SAVE_CONTROL = 2011
comptime SESSION_Q_PROGRAM_SAVE_TRAINING = 2012
comptime SESSION_Q_PROGRAM_SAVE = 2013
comptime SESSION_Q_PROGRAM_FREE = 2014
# lane parity-nn: Program.input_shapes / input_kinds / output_shapes / params (the door's program_initialize_owner
# fields, bindings/autograd_program_owner_pyapi_door.mojo:90-129) as one JSON document (python_attributes_from)
comptime SESSION_Q_PROGRAM_DESCRIBE = 2021
# lane w683 (Design 1 item 1 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md): Program / ImportedProgram
# io_layout, the typed descriptors of the inputs and outputs (int64 rows and TEXT names, no JSON)
comptime SESSION_Q_PROGRAM_IO_LAYOUT = 2022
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
comptime _F32P = Pointer[Float32, MutUntrackedOrigin]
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


def _owned_make(slot: _SlotPtr, state: Int, query: Int, a: SessionArgs, mut sink: SessionSink) raises:
    """lane P1c2: Program.distribute / Program.partition (a Program slot) and Session.load_distributed /
    Session.load_partitioned (a Session slot): the driver's id (autograd/owned_program_member.mojo) minted as a
    DistributedProgram (kind 5) / PartitionedProgram (kind 6) state output (C55; the source program stays an
    independent snapshot, so the new state holds nothing)."""
    var kind = OWNED_KIND_DISTRIBUTED if (query == OWNED_Q_DISTRIBUTE or query == OWNED_Q_LOAD_DISTRIBUTED) else OWNED_KIND_PARTITIONED
    var id = 0
    if query == OWNED_Q_DISTRIBUTE or query == OWNED_Q_PARTITION:
        if slot[].kind != SESSION_KIND_PROGRAM:
            raise Error("TypeError: only a Program captured by a Session distributes or partitions")
        var owner = _owner_slot(slot)
        id = owned_open(kind, owner[].sid, slot[].pid, a)
    else:
        if slot[].kind != SESSION_KIND_SESSION or slot[].addr == 0:
            raise Error("ValueError: this session is closed")
        id = owned_load(kind, a)
    var made = SessionSlot()
    made.kind = kind
    made.owner = state
    made.pid = id
    try:
        sink.out_state = _STORE.mint(made^)
    except error:
        owned_close(kind, id)
        raise error^
    sink.out_state_kind = kind


# ---------------------------------------------------------------- helpers


def _session_ptr[E: Exec & Movable & Deinitable](slot: _SlotPtr) raises -> Pointer[OpsSession[E], MutUntrackedOrigin]:
    """The open session of a Session slot (the door's "this session is closed" when closed)."""
    if slot[].addr == 0:
        raise Error("ValueError: this session is closed")
    return Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=slot[].addr)


def _owner_slot(program: _SlotPtr) raises -> _SlotPtr:
    """A Program's session slot (refused in the door's words when the session is gone or closed)."""
    if program[].pid == 0:
        raise Error("ValueError: this Program was freed")
    var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(program[].owner))
    if owner[].addr == 0:
        raise Error("ValueError: this session is closed")
    return owner


def _program_of_handle(handle: Int, what: String) raises -> _SlotPtr:
    """The Program slot a C state handle names (an ESTIMATOR value: `scan`'s cell, `custom_op`'s programs, a
    condition): resolved through the C state table once per call, then this store (no lock of the C table)."""
    if handle == 0:
        raise Error("TypeError: " + what + " must be a Program")
    var entry = member_state_find(handle)
    if entry[].family != SESSION_FAMILY:
        raise Error("TypeError: " + what + " must be a Program")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(entry[].state))
    if slot[].kind != SESSION_KIND_PROGRAM and slot[].kind != SESSION_KIND_IMPORTED:
        raise Error("TypeError: " + what + " must be a Program")
    if slot[].pid == 0:
        raise Error("ValueError: " + what + ": the Program was freed")
    return slot


def _source_of_handle(handle: Int, what: String) raises -> _SlotPtr:
    """The BatchSource slot a C state handle names (`source=`)."""
    var entry = member_state_find(handle)
    if entry[].family != SESSION_FAMILY:
        raise Error("TypeError: " + what + " takes a mojolearn.ops.BatchSource")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(entry[].state))
    if slot[].kind != SESSION_KIND_BATCH_SOURCE:
        raise Error("TypeError: " + what + " takes a mojolearn.ops.BatchSource")
    return slot


def _f32_bytes(values: List[Float32]) -> List[UInt8]:
    var data = List[UInt8](length=4 * len(values), fill=0)
    var dst = _F32P(unsafe_from_address=Int(data.unsafe_ptr()))
    for j in range(len(values)):  # parallel-exempt: one copy of an output already on the host (PACK), as host_array_py's memcpy
        dst[unsafe_offset=j] = values[j]
    return data^


def _shape_field(var name: String, sh: ShapeN, var data: List[UInt8], dtype: Int) -> ResultArray:
    """A RESULT field of `sh`'s rank and extents (a rank-0 tensor: one value)."""
    var rank = sh.ndim
    var rows = sh.d[0] if rank > 0 else 1
    var cols = 0
    if rank == 2:
        cols = sh.d[1]
    elif rank > 2:
        cols = sh.count() // rows if rows > 0 else 0
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        for a in range(rank):  # small-loop(rank: at most eight axes): shape metadata
            field.shape.append(sh.d[a])
    return field^


def _host_field(var name: String, h: HostArray) -> ResultArray:
    """One host result (a program output, a gradient) as a float32 RESULT field of its shape; int32 when its words are
    int32 values (token ids, the decode "tokens" history: `HostArray.int_words`), as the deleted door tagged them
    (old bindings/autograd_program_arrays_pyapi_door.mojo:239, lane deleted-doors-audit: they were read as floats)."""
    return _shape_field(name^, h.shape, _f32_bytes(h.data), MEMBER_I32 if h.int_words else MEMBER_F32)


def _output_field(k: Int, h: HostArray, ranks: List[Int], n_in: Int, integer: Bool = False) raises -> ResultArray:
    """Program output k as its RESULT field: `_host_field` at the shape the model declares (`ranks`, `n_in` the program's
    inputs: autograd/autograd_program_run.mojo `imported_declared_shape`), int32 when `integer` too."""
    return _shape_field("output" + String(k), imported_declared_shape(h.shape, ranks, n_in + k), _f32_bytes(h.data),
                        MEMBER_I32 if integer or h.int_words else MEMBER_F32)


def _program_inputs(p: OpsProgram, arrays: SessionArrays, first: Int, count: Int, dynamic: Bool, ranks: List[Int],
                    variable_rank: Bool = False) raises -> List[ProgramInput]:
    """`program_inputs` (bindings/autograd_program_pyapi_door.mojo:254) over the array block: `count` arrays from
    array `first`, one per program input, each of its input's kind and captured shape (rank when `dynamic`). `ranks`:
    an ImportedProgram's declared ranks (its slot's `hs`; empty for a Program): an input the model declares with one
    axis is taken with one, as the deleted door took it (old bindings/autograd_program_pyapi_door.mojo:738
    `_imported_capture_input`; the move into core refused it: "must keep its captured shape (1, 2); got (2)")."""
    if count != p.n_in:
        raise Error("ValueError: this program takes " + String(p.n_in) + " input arrays, got " + String(count))
    var out = List[ProgramInput](capacity=count)
    for k in range(p.n_in):  # driver-loop: over input descriptors, owners retained through replay
        var made = arrays.input(first + k, "numeric program input", p.in_kinds[k] == PROGRAM_IN_IDS, True)  # w642 N5
        var sh = made[1]
        if len(ranks) > 0:  # an imported model that declares a tensor of one axis or none: no other run makes the call
            sh = imported_input_shape(k, sh, p.in_shapes[k], ranks, dynamic, variable_rank)
        if (dynamic and not variable_rank and sh.ndim != p.in_shapes[k].ndim) or (
                not dynamic and not same_shape(sh, p.in_shapes[k])):
            raise Error("ValueError: input " + String(k) + " must keep its captured "
                        + ("rank" if dynamic else "shape") + " " + shape_text(p.in_shapes[k])
                        + "; got " + shape_text(sh))
        out.append(ProgramInput(made[0], sh, List[Float64](), List[Int64]()))
    return out^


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


def _json_text(doc: JsonDoc, root: Int) raises -> String:
    var bytes = List[UInt8]()
    json_write(doc, root, bytes)
    return String(from_utf8=Span(bytes))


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


def _open_session(record: Bool) raises -> Int:
    """A new session on this library's column (the executor pair of the module note), its id."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return ops_session_open[HostExec, OPS_HOST](HostExec(), record)
    else:
        var sid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), record)
        # A public Session's device executor is on the sequence context, not the x_cnn one: its CNN block ops drain
        # the session queue before each x_cnn entry (autograd/block_step_ops.mojo BlockStepScratch.cnn_other_queue).
        # The deleted door set it at every Session open (old bindings/autograd_session_lifetime_pyapi_pack.mojo:16-21,
        # lane r17-session-cnn's fix of the cross-column conv race); no successor did (lane deleted-doors-audit).
        # Once per session open; nothing on a host session reads it.
        ops_session[DeviceExec, OPS_DEVICE](sid)[].steps.cnn_other_queue = True
        return sid


def _uname_field(buf: List[UInt8], first: Int, width: Int) -> String:
    """One NUL-ended field of a `struct utsname` buffer."""
    var bytes = List[UInt8]()
    for k in range(width):  # small-loop(one utsname field's bytes: at most 256)
        var b = buf[first + k]
        if b == 0:
            break
        bytes.append(b)
    return String(unsafe_from_utf8=bytes^)


def _platform_word() -> String:
    """The checkpoint's provenance platform word (lane nn1b; Python writes `platform.platform()`,
    bindings/autograd_program_save_pyapi_door.mojo). platform.platform() is assembled by the Python interpreter from
    uname(2) AND from what only the interpreter knows (macOS's product version from its plist, the C library's name
    and version through the interpreter's own executable, the interpreter's bits): a library with no interpreter
    cannot know those parts, so the C library writes the uname(2) parts platform.platform() starts with, joined as it
    joins them: `<system>-<release>-<machine>` (for example `Linux-6.8.0-45-generic-x86_64`, `Darwin-24.5.0-arm64`).
    Provenance only: the program's bytes and its verify sidecar's replay are the same. Once per save."""
    # struct utsname: five fields of 256 bytes on macOS (sysname, nodename, release, version, machine); six of 65 on
    # Linux (the same five, then domainname)
    var width = 256 if CompilationTarget.is_macos() else 65
    var fields = 5 if CompilationTarget.is_macos() else 6
    var buf = List[UInt8](length=width * fields, fill=UInt8(0))
    var rc = Int(external_call["uname", c_int](buf.unsafe_ptr()))
    if rc != 0:
        return String("mojolearn-core C library")
    var system = _uname_field(buf, 0, width)
    var release = _uname_field(buf, 2 * width, width)
    var machine = _uname_field(buf, 4 * width, width)
    _ = len(buf)  # read through its pointer by uname: alive past the reads
    return system + "-" + release + "-" + machine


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
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String,
) raises -> Int:
    """What `name` names (PATH_*), the signature of a class or a member read at its first call in this session. The names of
    X's columns and the hash of the model are attributes every class has, which no schema row lists."""
    if name in s[].fnn.signatures:
        return s[].fnn.signatures[name].path
    var text = String("")
    var path = PATH_MEMBER
    if not name.endswith(".feature_names_in_") and not name.endswith(".model_sha256"):
        path = verify_c_member_signature(name, text)
    if path != PATH_FUNCTION:
        s[].fnn.signatures[name] = _member_signature_read(path, text)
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
        var sig = s[].fnn.signatures[asked.name].copy()
        _flag_method(sig, marked, asked)
        _ = _signed(s, asked.name)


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
            if query == _SOP_EMBEDDING:
                session_embedding_refusals(a)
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
        sink.put_int(0, "result", session_input_tensor(s[], input, as_ids, query == _SOP_STATE, requires_grad))
        _ = input^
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
        var sh = s[].shape_nd(session_h(a, 0))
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
            sink.put_int(0, "result", s[].jvp(a.integer(0, "output", 1), inputs, directions))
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
    if query == _SOP_PROGRAM_RUN:
        # ops door:821: Session.run(program, *arrays, dynamic_shapes=False, optimize=False)
        var program = _program_of_handle(a.handle_of(0), "program")
        if program[].owner != handle:
            raise Error("ValueError: Program belongs to another Session")
        var out_ids = _program_out_ids(s[], program[].pid, program[].ints)
        _program_execute[E, KIND](s, sid, program[].pid, arrays, 0, arrays.count, a.truthy(1), a.truthy(2), False,
                                  False, sink, out_ids, program[].hs)
        return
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
        var head = asked.name.as_bytes()[0] if asked.name.byte_length() > 0 else UInt8(0)
        if (slot[].fitted or (head >= UInt8(65) and head <= UInt8(90)) or head == UInt8(95)
                or asked.name.startswith("make_")):
            var path = _signed(s, asked.name)
            if path != PATH_FUNCTION:
                slot[].fitted = True  # (SessionSlot: a Program's word, no Session read it: this one holds estimators)
            _estimator_asked(s, path, asked)
            if path == PATH_CLASS:
                made = s[].fnn.signatures[asked.name].kwds_class.copy()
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
        var first = s[].op(OPS_FUNCTION, slot[].hs, words, slot[].fs)
        # the answer's tensors, their names beside them, and how many of them it unpacks into: a language gives the
        # tensor itself for one, a tuple with names for several; the class of each that is an estimator, and which one the
        # estimator that was called is from here on
        var names = List[String]()
        var classes = List[String]()
        var leading = 1
        var now = 0
        var outs = s[].function_outputs(first, name, names, leading, classes, now)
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
    return o[].program(program[].pid)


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
        if not a.nil(7):
            if not a.is_text(7):
                raise Error("TypeError: rope_scaling must be None or a dict")
            var raw = List[UInt8]()
            var bytes = a.text(7).as_bytes()
            for j in range(len(bytes)):  # small-loop(the bytes of one small JSON object, once per block)
                raw.append(bytes[j])
            var doc = JsonDoc()
            var root = json_parse(doc, raw)
            if json_kind(doc, root) != JSON_OBJECT:
                raise Error("TypeError: rope_scaling must be None or a dict")
            var kind_node = json_member(doc, root, "type")
            if kind_node < 0:
                kind_node = json_member(doc, root, "rope_type")
            if kind_node < 0:
                raise Error("KeyError: 'rope_type'")
            scaling_kind = json_string(doc, kind_node)
            scaling_factor = _json_f32(doc, root, "factor", "rope_scaling factor")
            if scaling_kind == "llama3":
                scaling_low = _json_f32(doc, root, "low_freq_factor", "low_freq_factor")
                scaling_high = _json_f32(doc, root, "high_freq_factor", "high_freq_factor")
                var orig = json_member(doc, root, "original_max_position_embeddings")
                if orig < 0:
                    raise Error("KeyError: 'original_max_position_embeddings'")
                scaling_original = json_number_int(doc, orig)
                if scaling_original < 1:
                    raise Error("ValueError: original_max_position_embeddings must be >= 1")
        var option_words = session_attention_option_words(
            block_ints[4], block_ints[6], a.word(11), a.word(14), a.f32(6, "rope_theta"),
            scaling_kind, scaling_factor, scaling_low, scaling_high, scaling_original,
            0 if a.nil(8) else a.integer(8, "rope_dim", 1), a.truthy(9), a.truthy(10),
            a.f32(12, "norm_eps"), a.truthy(13), a.truthy(15), a.truthy(16),
            Float32(0) if a.nil(17) else a.f32(17, "attn_softcap"))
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


def _json_f32(doc: JsonDoc, root: Int, key: String, name: String) raises -> Float32:
    var node = json_member(doc, root, key)
    if node < 0:
        raise Error("KeyError: '" + key + "'")
    if json_kind(doc, node) != JSON_NUMBER:
        raise Error("TypeError: " + name + " must be a native real scalar without conversion hooks")
    return Float32(atof(json_string(doc, node)))


# ---------------------------------------------------------------- the Program's methods


#: capi MOJOLEARN_ARRAY_INOUT (capi/capi_abi.mojo CAPI_ARRAY_INOUT 512): in an array block's dtype word, "the core writes
#: this array". Lane w683 (ABI 17): with MOJOLEARN_LAYOUT_DEVICE beside it, a device array the caller gives as one of a
#: device run's OUTPUTS (PyTorch's `out`): the explicit word that tells an output from an input (never the count)
comptime _ARRAY_INOUT = 512
#: capi MOJOLEARN_LAYOUT_DEVICE (core/member_host_door.mojo MEMBER_LAYOUT_DEVICE)
comptime _ARRAY_DEVICE = 16384


def _out_tail(arrays: SessionArrays, first: Int, count: Int) -> Int:
    """Lane w683: how many entries END the block as a device run's caller-given outputs (MOJOLEARN_ARRAY_INOUT with
    MOJOLEARN_LAYOUT_DEVICE in the dtype word). One bit test for a block whose last entry is not one (every host run
    and every run that asks the core to allocate its outputs); a few for a run given its outputs. Once per call."""
    if count <= 0 or arrays.dtypes == 0:
        return 0
    var tail = 0
    var k = first + count - 1
    while k >= first:  # small-loop(the call's trailing output arrays: none, or one per program output)
        var word = Int(_I64P(unsafe_from_address=arrays.dtypes)[unsafe_offset=k])
        if (word & (_ARRAY_INOUT | _ARRAY_DEVICE)) != (_ARRAY_INOUT | _ARRAY_DEVICE):
            break
        tail += 1
        k -= 1
    return tail


def _program_device_run(p: OpsProgram, sid: Int, pid: Int, arrays: SessionArrays, first: Int, count: Int,
                        prepared: Bool, int_outs: List[Int], ranks: List[Int], mut sink: SessionSink,
                        stream: Int = 0) raises:
    """Lane forms-c (ABI 15; capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE): a Program's run on device arrays the
    CALLER owns (the old door's device route of ImportedProgram.run_torch, bindings/autograd_torch_program_pyapi_door.mojo
    and bindings/autograd_device_provider_pyapi_unpack.mojo, over the same body autograd/program_device_execution.mojo
    `program_device_execute`). Inputs are read device to device into the program's input slots; nothing crosses the
    host. Borrowed for the call: the caller finished its writes to the inputs before it (the adapter synchronizes its
    framework's stream) and the outputs are written when it returns (the core synchronizes its own queue). Every array
    on this library's device (`SessionArrays.device_input` refuses any other in words); no optimize, dynamic shapes or
    profile (the old device route took none). Once per call: driver loops over the program's inputs and outputs.
    LANE w683 (ABI 17; Design 1 item 2 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md), OUTPUTS BY ONE RULE,
    SAID BY AN EXPLICIT WORD: the block is the program's n_in inputs, then, only when the caller gives its own output
    arrays (PyTorch's `out`), one device array per program output (4-byte words in C order: float32, or int32 for an
    integer output) each marked MOJOLEARN_ARRAY_INOUT in its dtype word, which the core writes. With no output arrays
    the core ALLOCATES each output on the inputs' device (core/device_result.mojo `device_result_alloc`) and
    answers RESULT fields `output0` ... that live there (core/device_result.mojo `device_result_field`: exported with
    mojolearn_result_dlpack as kDLCUDA / kDLROCM tensors, freed with the RESULT). Was (ABI 15/16): the inputs, then
    ALWAYS one output array per program output, told apart by the count (a caller's off-by-one became the other
    behaviour without a word): replaced, no second form kept. Refused in words naming both counts: inputs other than
    n_in, output arrays other than 0 or n_out."""
    if prepared:
        raise Error("TypeError: a run on device arrays takes no optimize, dynamic shapes or profile; pass host arrays "
                    + "for those")
    var n_in = p.n_in
    var n_out = len(p.out_shapes)
    var given_out = _out_tail(arrays, first, count)
    if count - given_out != n_in:
        raise Error("ValueError: a run on device arrays takes the program's " + String(n_in) + " input arrays, got "
                    + String(count - given_out) + " (output arrays, when given, follow them, each marked "
                    + "MOJOLEARN_ARRAY_INOUT)")
    if given_out != 0 and given_out != n_out:
        raise Error("ValueError: a run on device arrays takes no output arrays (the core allocates them on the inputs' "
                    + "device) or one per program output (" + String(n_out) + "), got " + String(given_out))
    var allocate = given_out == 0
    if allocate and sink.results == 0:
        # audit w683a: the core's own outputs are answered ONLY as RESULT fields (SessionSink.put_field drops a field
        # when the caller asked no RESULT, which would leave the allocated device words with no holder to free them):
        # refused in words before anything is allocated. One compare per device run
        raise Error("ValueError: a run on device arrays given no output arrays answers its outputs as RESULT fields on "
                    + "the device: ask for the RESULT, or give one output array per program output (" + String(n_out)
                    + "), each marked MOJOLEARN_ARRAY_INOUT")
    var srcs = List[CastIn](capacity=n_in)
    var shapes = List[ShapeN](capacity=n_in)
    for k in range(n_in):  # driver-loop: over the program's declared inputs (descriptors only)
        if not arrays.device(first + k):
            raise Error("ValueError: the inputs use different devices: input " + String(k) + " is a host array among "
                        + "device arrays; give every input on the same device")
        var made = arrays.device_input(first + k, "numeric program input", p.in_kinds[k] == PROGRAM_IN_IDS, True)  # w642
        srcs.append(made[0])
        shapes.append(imported_input_shape(k, made[1], p.in_shapes[k], ranks, False, False))  # lane w979: `ranks`
    var counts = List[Int](capacity=n_out)
    var addresses = List[Int](capacity=n_out)
    var texts = List[String](capacity=n_out)
    var floats = List[Bool](capacity=n_out)  # lane w451a-audit: a float32 output gets the device publishing pass
    for k in range(n_out):  # driver-loop: over the program's declared outputs (descriptors only)
        if allocate:
            # lane w683: the core's own output, of the program's declared shape, float32 or int32 (an ImportedProgram's
            # int32 output, `int_outs`, made once at import_model)
            counts.append(p.out_shapes[k].count())
            texts.append(shape_text(p.out_shapes[k]))
            floats.append(not (k < len(int_outs) and int_outs[k] != 0))
            continue
        var what = "program output " + String(k)
        var made = arrays.device_input(first + n_in + k, what, False)
        if made[0].itemsize != 4 or not made[0].is_c_order():
            raise Error("TypeError: " + what + " must hold 4-byte elements (float32, or int32 for an integer output) "
                        + "in C order")
        counts.append(made[1].count())
        addresses.append(made[0].addr)
        texts.append(shape_text(made[1]))
        floats.append(made[0].kind == CAST_KIND_FLOAT)  # (an int32 output's words are never read as floats)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # (unreached: `device_input` refuses every device array in the CPU library)
        raise Error("TypeError: the CPU library reads host arrays only")
    else:
        var owners = List[Int]()
        # lane w687: `stream`, the caller's stream handle (the run's `stream` keyword), waited on by the library's queue
        # once before the first read (program_device_execution.mojo); 0: the caller synchronized
        program_device_execute[OPS_DEVICE](sid, pid, srcs, shapes, counts, addresses, texts, floats, allocate, owners,
                                           stream)
        if allocate:
            # lane w683: each output a RESULT device field over the device words the run allocated (moved to the
            # RESULT: its last holder frees them, core/device_result.mojo); once per output of the call
            var taken = 0
            try:
                for k in range(n_out):  # driver-loop: over the program's outputs (descriptors only)
                    var extents = imported_declared_shape(p.out_shapes[k], ranks, n_in + k).dims()
                    sink.put_field(device_result_field("output" + String(k), MEMBER_F32 if floats[k] else MEMBER_I32,
                                                       extents, addresses[k], owners[k]))
                    taken += 1
            except error:
                # the outputs no field took are freed here (a taken one goes with its RESULT)
                for k in range(taken, len(owners)):  # driver-loop: over the run's outputs (refusal path)
                    device_result_free(owners[k])
                raise error


def _program_out_ids[E: Exec & Movable & Deinitable](s: OpsSession[E], pid: Int, declared: List[Int]) raises -> List[Int]:
    """1 per output of program `pid` whose words are int32, empty when none is: an ImportedProgram's `declared` ones
    (its slot's `ints`), else what capture or the saved record kept (OpsProgram.out_ids). Once per run (lane w878)."""
    if len(declared) > 0:
        return declared.copy()
    return s.programs[s._program_index(pid)].out_ids.copy()


def _program_execute[E: Exec & Movable & Deinitable, KIND: Int](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], sid: Int, pid: Int, arrays: SessionArrays, first: Int,
    count: Int, dynamic: Bool, optimize: Bool, profile: Bool, variable_rank: Bool, mut sink: SessionSink,
    int_outs: List[Int], ranks: List[Int], stream: Int = 0,
) raises:
    """`ops_program_execute_py` (bindings/autograd_program_pyapi_door.mojo:372): the fixed-shape route
    (`_program_run_fixed`: the outputs written into the caller's dsts when it sized them, else RESULT fields
    `output0` ...) or the prepared route (dynamic shapes, optimize, profile). Lane forms-c: a block of the caller's
    device arrays is the DEVICE route (`_program_device_run`; two bit tests per call: the first array's word and the
    last one's, which is a device output in every device run, so a host input among device arrays meets the device
    route's words). `int_outs`: an ImportedProgram's outputs declared int32 (1; its slot's `ints`, made once at
    import_model), tagged int32 in the RESULT and never written into a caller's float32 dst, as the deleted door
    returned them (old bindings/autograd_program_pyapi_door.mojo:845-846 `output_array_dims(want, "int32")`; audit
    deleted-doors-audit: they were tagged float32); empty for a Program (one length compare per output). `ranks`: an
    ImportedProgram's declared ranks (its slot's `hs`, autograd/autograd_program_run.mojo `imported_ranks`): an input or
    output the model declares with one axis, or an output with none, has that shape here (lane w979); empty for a
    Program and for a model that declares none (one length compare per tensor)."""
    if count > 0 and (arrays.device(first) or arrays.device(first + count - 1)):
        _program_device_run(s[].programs[s[]._program_index(pid)], sid, pid, arrays, first, count,
                            dynamic or optimize or profile, int_outs, ranks, sink, stream)
        return
    if stream != 0:
        # lane w687a: a run on host arrays reads them on the host now; a stream it would not wait on is refused in
        # words, never accepted and ignored (pinned host memory a kernel writes must be synchronized first). One compare
        raise Error("ValueError: run(stream=...) waits on a CUDA / HIP stream before reading CUDA / ROCm tensors; these "
                    + "inputs are host arrays: synchronize their producer and give stream=0")
    if not profile and not optimize and not dynamic:
        var pi = s[]._program_index(pid)
        if s[].tape.is_recording():
            raise Error("program execution requires an inference session")
        var inputs = _program_inputs(s[].programs[pi], arrays, first, count, False, ranks)
        var srcs = List[CastIn](capacity=len(inputs))
        for k in range(len(inputs)):  # driver-loop: over program input descriptors
            srcs.append(inputs[k].src)
        var n_out = len(s[].programs[pi].out_shapes)
        var dsts = List[FP](capacity=n_out)
        var held = List[List[UInt8]]()
        var direct = List[Bool](capacity=n_out)
        for k in range(n_out):  # driver-loop: over program outputs, one result array each
            var at = sink.dst(k)
            if (at != 0 and (sink.dst_dtype(k) & MEMBER_DTYPE_MASK) == MEMBER_F32
                    and not (k < len(int_outs) and int_outs[k] != 0)):
                dsts.append(FP(unsafe_from_address=at))
                direct.append(True)
                held.append(List[UInt8]())
            else:
                held.append(List[UInt8](length=4 * s[].programs[pi].out_shapes[k].count(), fill=0))
                dsts.append(FP(unsafe_from_address=Int(held[k].unsafe_ptr())))
                direct.append(False)
        s[].run_program(pid, srcs, dsts)
        _ = inputs^
        for k in range(n_out):  # driver-loop: over program outputs (the ones the caller gave no dst)
            if not direct[k]:
                var data = List[UInt8]()
                swap(data, held[k])
                sink.put_field(_shape_field("output" + String(k),
                    imported_declared_shape(s[].programs[pi].out_shapes[k], ranks, len(srcs) + k), data^,
                    MEMBER_I32 if (k < len(int_outs) and int_outs[k] != 0) else MEMBER_F32))
        _ = len(held)
        return
    var plan = program_execute_prepare[E, KIND](sid, pid, sid, optimize, profile)
    var inputs = _program_inputs(plan.program, arrays, first, count, dynamic, ranks, variable_rank)
    var r = program_execute_run[E, KIND](sid, plan, inputs^, profile)
    for k in range(len(r.outputs)):  # driver-loop: over program outputs
        sink.put_field(_output_field(k, r.outputs[k], ranks, count, k < len(int_outs) and int_outs[k] != 0))
    if not profile:
        return
    var doc = JsonDoc()
    var report = json_add_object(doc)
    # w31-pa (box run 0098, parity_a program row 5): the executor's counters over the run (program_execute_run's
    # `executor`, its execution profile begun and ended around the run) as the report's "executor", the old door's
    # key (8d12e1df4b ops_program_execute_py: report["executor"] = execution_profile_object(...)); the move into core
    # measured them and dropped them
    json_put(doc, report, "executor", _execution_profile_json(doc, r.executor))
    json_put(doc, report, "timing", json_add_string(doc, "host enqueue and synchronized wait; profiling serializes the queue"))
    json_put(doc, report, "original_nodes", json_add_int(doc, plan.original_nodes))
    json_put(doc, report, "executed_nodes", json_add_int(doc, plan.program.n_nodes()))
    json_put(doc, report, "input_logical_bytes", json_add_int(doc, r.upload_bytes))
    json_put(doc, report, "input_device_bytes", json_add_int(doc, r.input_bytes))
    json_put(doc, report, "output_bytes", json_add_int(doc, r.download_bytes))
    json_put(doc, report, "parameter_bytes", json_add_int(doc, r.parameter_bytes))
    json_put(doc, report, "peak_tape_reserved_bytes", json_add_int(doc, s[].program_trace.peak_tape_bytes))
    json_put(doc, report, "upload_and_cast_ns", json_add_int(doc, r.upload_ns))
    json_put(doc, report, "download_and_allocate_ns", json_add_int(doc, r.download_ns))
    json_put(doc, report, "node_sync_count", json_add_int(doc, s[].program_trace.sync_count))
    json_put(doc, report, "node_sync_ns", json_add_int(doc, s[].program_trace.sync_ns))
    var rows = json_add_array(doc)
    for j in range(len(s[].program_trace.nodes)):  # driver-loop: over diagnostic rows
        var row = json_add_object(doc)
        json_put(doc, row, "node", json_add_int(doc, s[].program_trace.nodes[j]))
        json_put(doc, row, "source_node", json_add_int(doc,
                 plan.optimization.source_nodes[s[].program_trace.nodes[j]]))
        json_put(doc, row, "op", json_add_string(doc, program_op_name(s[].program_trace.codes[j])))
        json_put(doc, row, "output_bytes", json_add_int(doc, s[].program_trace.output_bytes[j]))
        json_put(doc, row, "enqueue_ns", json_add_int(doc, s[].program_trace.enqueue_ns[j]))
        json_put(doc, row, "wait_ns", json_add_int(doc, s[].program_trace.wait_ns[j]))
        json_push(doc, rows, row)
    json_put(doc, report, "nodes", rows)
    sink.put_text("profile", _json_text(doc, report))


def _execution_profile_json(mut doc: JsonDoc, p: ExecutionProfile) -> Int:
    """An executor's counters as the "mojolearn-execution-profile/1" object (Session.execution_profile_end's document
    and a profiled Program run's "executor": ONE writer for both). Its node in `doc`."""
    var d = json_add_object(doc)
    json_put(doc, d, "format", json_add_string(doc, "mojolearn-execution-profile/1"))
    json_put(doc, d, "device", json_add_string(doc, String(p.device)))
    json_put(doc, d, "complete", json_add_bool(doc, p.opaque_calls == 0))
    json_put(doc, d, "opaque_external_calls", json_add_int(doc, p.opaque_calls))
    json_put(doc, d, "allocations", json_add_int(doc, p.allocations))
    json_put(doc, d, "allocated_bytes", json_add_int(doc, p.allocated_bytes))
    json_put(doc, d, "frees", json_add_int(doc, p.frees))
    json_put(doc, d, "freed_bytes", json_add_int(doc, p.freed_bytes))
    json_put(doc, d, "live_bytes", json_add_int(doc, p.live_bytes))
    json_put(doc, d, "retained_bytes", json_add_int(doc, p.retained_bytes))
    json_put(doc, d, "peak_retained_bytes", json_add_int(doc, p.peak_retained_bytes))
    json_put(doc, d, "upload_calls", json_add_int(doc, p.upload_calls))
    json_put(doc, d, "upload_bytes", json_add_int(doc, p.upload_bytes))
    json_put(doc, d, "download_calls", json_add_int(doc, p.download_calls))
    json_put(doc, d, "download_bytes", json_add_int(doc, p.download_bytes))
    json_put(doc, d, "sync_calls", json_add_int(doc, p.sync_calls))
    return d


def _program_component(handle: Int, owner: Int, what: String) raises -> Int:
    """`_component` (bindings/autograd_program_public_dispatch_pyapi_pack.mojo): a Program of the same session."""
    var slot = _program_of_handle(handle, what)
    if slot[].owner != owner:
        raise Error("ValueError: control and training components must belong to the same session")
    return slot[].pid


def _fit_parameters(a: SessionArgs, k: Int) raises -> Tuple[Bool, List[Int]]:
    """Program.fit's `parameters`: None (every captured parameter), one id or a list of ids."""
    var selected = List[Int]()
    if a.nil(k):
        return (False, selected^)
    if a.is_int(k):
        selected.append(a.integer(k, "parameter", 1))
    else:
        selected = a.ints(k, "parameter", 1)
    return (True, selected^)


struct _NamedInputs(Movable):
    """The caller's array block reordered to an ImportedProgram's declared inputs (the words a SessionArrays views:
    kept alive by the caller of `_imported_inputs` until the run returns)."""
    var arrays: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]

    def __init__(out self):
        self.arrays = List[Int]()
        self.ranks = List[Int64]()
        self.shapes = List[Int]()
        self.dtypes = List[Int64]()


def _io_names(io: String, which: String) raises -> List[String]:
    """The declared names of an ImportedProgram's `which` ("inputs" or "outputs") from its io JSON (made once at
    import_model, `session_member_import`): one parse of a few hundred bytes. Read by a named run (`_imported_inputs`)
    and by io_layout (lane w683: the one reader of the names, moved out of `_imported_inputs`), never per element."""
    var raw = List[UInt8]()
    var bytes = io.as_bytes()
    for j in range(len(bytes)):  # small-loop(the descriptors' JSON, a few hundred bytes, once per such call)
        raw.append(bytes[j])
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    var items = json_member(doc, root, which)
    var n = json_count(doc, items)
    var names = List[String](capacity=n)
    for q in range(n):  # driver-loop: over the model's declared inputs or outputs (descriptors)
        names.append(json_string(doc, json_item(doc, json_item(doc, items, q), 0)))
    return names^


comptime _IO_LAYOUT_WORDS = 12


def _io_layout_rows(shapes: List[ShapeN], ints: List[Bool], ranks: List[Int], first: Int) raises -> List[UInt8]:
    """Lane w683 (io_layout): one row of _IO_LAYOUT_WORDS int64 words per tensor: rank, extents 0 .. 7 (0 past the
    rank), the MOJOLEARN_DTYPE_* code the program reads or writes without a cast (float32 0, or int32 2 where `ints`),
    the element bytes (4) and the byte count. Once per io_layout call: driver loop over the program's tensors.
    `ranks` from `first`: the ranks an imported model declares for them (`_program_execute`): the shapes a run takes
    and answers."""
    var data = List[UInt8](length=8 * _IO_LAYOUT_WORDS * len(shapes), fill=0)
    var w = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(shapes)):  # driver-loop: over the program's declared tensors (descriptors only)
        var row = k * _IO_LAYOUT_WORDS
        var sh = imported_declared_shape(shapes[k], ranks, first + k)
        w[unsafe_offset=row] = Int64(sh.ndim)
        for a in range(sh.ndim):  # small-loop(rank: at most eight axes): shape metadata
            w[unsafe_offset=row + 1 + a] = Int64(sh.d[a])
        w[unsafe_offset=row + 9] = Int64(MEMBER_I32 if ints[k] else MEMBER_F32)
        w[unsafe_offset=row + 10] = Int64(4)
        w[unsafe_offset=row + 11] = Int64(4 * shapes[k].count())
    return data^


def _io_layout_names(names: List[String]) -> List[UInt8]:
    """A TEXT field's bytes: each name and its NUL, back to back."""
    var data = List[UInt8]()
    for k in range(len(names)):  # driver-loop: over the program's declared tensors (descriptors only)
        for b in names[k].as_bytes():  # small-loop(one name's bytes)
            data.append(b)
        data.append(0)
    return data^


def _variadic_key(key_at: Int) -> Bool:
    """The caller's key at `key_at` (a NUL-terminated name) is "arrays", the variadic parameter's OWN name in the schema
    (core/schema/nn_session.json ImportedProgram.run `arrays`): the inputs given as that parameter, in order, never a
    declared input's name (lane w696: the C replay keys every array by its parameter, so ImportedProgram.run was refused
    "the model has no input 'arrays'"; member cases catalog_import.mnist_12_import_run, defaults.fn__importers__onnx__
    read). Such inputs are positional (the count is checked against the declared inputs), so a model whose own input
    is named "arrays" still binds them in order. At most seven byte compares per keyed input, once per call."""
    var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=key_at)
    return (p[unsafe_offset=0] == UInt8(97) and p[unsafe_offset=1] == UInt8(114) and p[unsafe_offset=2] == UInt8(114) and p[unsafe_offset=3] == UInt8(97)
            and p[unsafe_offset=4] == UInt8(121) and p[unsafe_offset=5] == UInt8(115) and p[unsafe_offset=6] == UInt8(0))


def _imported_inputs(io: String, given: SessionArrays, n_in: Int, mut held: _NamedInputs) raises -> SessionArrays:
    """ImportedProgram.run / profile / run_dynamic: the inputs by position or BY NAME, as the deleted door read them
    (old bindings/autograd_program_pyapi_door.mojo:779-811 `ops_imported_run_py`, lane deleted-doors-audit: the
    schema's run is "named", but nothing read the names, so named inputs in another order bound the wrong arrays).
    Named: every caller key a declared input, every declared input given, reordered into the declared order; the
    door's four refusals in its words. The arrays are not copied: only their words are reordered into `held`.
    Positional (no caller key: every C caller that passes array_keys NULL, the core verify's positional lanes): one
    compare of the count against `n_in` (the program's inputs, which import_model made the declared inputs), no
    parse. Named only: one parse of the io JSON (a few hundred bytes) and the names, paid by the caller who names
    (audit deleted-doors-audit-AUDIT: was parsed on every run, positional ones included)."""
    # lane w683 (ABI 17): a device run's caller-given output arrays END the block (MOJOLEARN_ARRAY_INOUT with
    # MOJOLEARN_LAYOUT_DEVICE, `_out_tail`: one bit test when there are none); they are no input: never named, never
    # counted here, and passed on after the inputs as given (the device route checks their count)
    var tail = _out_tail(given, 0, given.count)
    var n_given = given.count - tail
    var keyed = 0
    if given.keys != 0:
        for i in range(n_given):  # small-loop(the caller's inputs: a handful)
            var key_at = _IP(unsafe_from_address=given.keys)[unsafe_offset=i]
            if key_at != 0 and not _variadic_key(key_at):
                keyed += 1
    if keyed == 0:
        if n_given != n_in:
            raise Error("ValueError: the model takes " + String(n_in) + " inputs, got " + String(n_given))
        return given
    if keyed != n_given:
        raise Error("ValueError: pass the inputs either in order or by name, not both")
    var names = _io_names(io, "inputs")
    var n = len(names)
    var keys = List[String](capacity=n_given)
    for i in range(n_given):  # small-loop(the caller's inputs: a handful)
        var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_IP(unsafe_from_address=given.keys)[unsafe_offset=i])
        var k = List[UInt8]()
        var b = 0
        while p[unsafe_offset=b] != 0:  # small-loop(one name's bytes)
            k.append(p[unsafe_offset=b])
            b += 1
        keys.append(String(unsafe_from_utf8=k^))
    for i in range(len(keys)):  # small-loop(the caller's inputs: a handful)
        var known = False
        for q in range(n):  # small-loop(the declared inputs)
            if names[q] == keys[i]:
                known = True
        if not known:
            var listed = String("")
            for q in range(n):  # small-loop(the declared inputs, refusal path only)
                listed += (", " if q > 0 else "") + names[q]
            raise Error("ValueError: the model has no input '" + keys[i] + "' (inputs: " + listed + ")")
    for q in range(n):  # driver-loop: over the model's declared inputs
        var at = -1
        for i in range(len(keys)):  # small-loop(the caller's inputs: a handful)
            if keys[i] == names[q]:
                at = i
        if at < 0:
            raise Error("ValueError: input '" + names[q] + "' is missing")
        held.arrays.append(_IP(unsafe_from_address=given.arrays)[unsafe_offset=at])
        held.ranks.append(_I64P(unsafe_from_address=given.ranks)[unsafe_offset=at] if given.ranks != 0 else Int64(0))
        held.shapes.append(_IP(unsafe_from_address=given.shapes)[unsafe_offset=at] if given.shapes != 0 else 0)
        held.dtypes.append(_I64P(unsafe_from_address=given.dtypes)[unsafe_offset=at])
    for i in range(n_given, given.count):  # small-loop(lane w683: the device run's output arrays, after the inputs)
        held.arrays.append(_IP(unsafe_from_address=given.arrays)[unsafe_offset=i])
        held.ranks.append(_I64P(unsafe_from_address=given.ranks)[unsafe_offset=i] if given.ranks != 0 else Int64(0))
        held.shapes.append(_IP(unsafe_from_address=given.shapes)[unsafe_offset=i] if given.shapes != 0 else 0)
        held.dtypes.append(_I64P(unsafe_from_address=given.dtypes)[unsafe_offset=i])
    return SessionArrays(Int(held.arrays.unsafe_ptr()), n + tail, Int(held.ranks.unsafe_ptr()),
                         Int(held.shapes.unsafe_ptr()), Int(held.dtypes.unsafe_ptr()))


def _program_method[E: Exec & Movable & Deinitable, KIND: Int](
    slot: _SlotPtr, query: Int, a: SessionArgs, arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """One Program method (bindings/autograd_program_public_dispatch_pyapi_pack.mojo `ops_program_public_execute_py`
    over typed values). The Program's `*arrays` are the array block (C54 variadic, in capture order), then the
    named arrays of the method (`targets`, the validation set) after them."""
    if query == SESSION_Q_PROGRAM_FREE:
        if slot[].pid != 0:
            var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(slot[].owner))
            if owner[].addr != 0:
                var o = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=owner[].addr)
                o[].program_free(slot[].pid)
            slot[].pid = 0
        return
    var owner = _owner_slot(slot)
    var s = _session_ptr[E](owner)
    var sid = owner[].sid
    var pid = slot[].pid
    if query == SESSION_Q_PROGRAM_RUN or query == SESSION_Q_PROGRAM_PROFILE or query == SESSION_Q_PROGRAM_RUN_DYNAMIC:
        var block = arrays
        var held = _NamedInputs()
        if slot[].kind == SESSION_KIND_IMPORTED:
            # ImportedProgram: positional or by name (lane deleted-doors-audit); one compare for a Program
            block = _imported_inputs(slot[].io, arrays, s[].programs[s[]._program_index(pid)].n_in, held)
        var out_ids = _program_out_ids(s[], pid, slot[].ints)
        if query == SESSION_Q_PROGRAM_RUN_DYNAMIC:
            # run_dynamic(*arrays, optimize=False, profile=False): dynamic_shapes 2 (compatibility checked at each node)
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, True, a.truthy(0), a.truthy(1), True, sink,
                                      out_ids, slot[].hs)
        elif query == SESSION_Q_PROGRAM_RUN and slot[].kind == SESSION_KIND_IMPORTED:
            # lane w687: ImportedProgram.run / run_torch(*arrays, stream=0): its one parameter, the caller's stream
            # handle (no dynamic shapes or optimize: it had no parameters before, so a.truthy(0) / (1) read False)
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, False, False, False, False, sink,
                                      out_ids, slot[].hs, a.integer(0, "stream", 0))
        elif query == SESSION_Q_PROGRAM_RUN:
            # run(*arrays, dynamic_shapes=False, optimize=False, stream=0) (lane w687: the stream, parameter 2)
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, a.truthy(0), a.truthy(1), False, False,
                                      sink, out_ids, slot[].hs, a.integer(2, "stream", 0))
        else:
            # profile(...): run's form with the report
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, a.truthy(0), a.truthy(1),
                                      query == SESSION_Q_PROGRAM_PROFILE, False, sink, out_ids, slot[].hs)
        _ = held^  # the reordered words the run read, kept alive past it
        return
    if query == SESSION_Q_PROGRAM_IO_LAYOUT:
        # lane w683 (Design 1 item 1): THE TYPED DESCRIPTORS, asked once per program (a program's layout never changes
        # after it is made): `inputs` / `outputs` int64 (n, 12) rows (`_io_layout_rows`), `input_names` /
        # `output_names` TEXT (an ImportedProgram's declared names; a Program's input0 ... / output0 ...). Read in place
        ref d = s[].programs[s[]._program_index(pid)]
        var in_ints = List[Bool](capacity=len(d.in_shapes))
        for k in range(len(d.in_shapes)):  # driver-loop: over the program's inputs (descriptors, once per read)
            in_ints.append(k < len(d.in_kinds) and d.in_kinds[k] == PROGRAM_IN_IDS)
        var out_ids = _program_out_ids(s[], pid, slot[].ints)
        var out_ints = List[Bool](capacity=len(d.out_shapes))
        for k in range(len(d.out_shapes)):  # driver-loop: over the program's outputs (descriptors, once per read)
            out_ints.append(k < len(out_ids) and out_ids[k] != 0)
        var in_names = List[String]()
        var out_names = List[String]()
        if slot[].kind == SESSION_KIND_IMPORTED:
            in_names = _io_names(slot[].io, "inputs")
            out_names = _io_names(slot[].io, "outputs")
        else:
            for k in range(len(d.in_shapes)):  # driver-loop: over the program's inputs
                in_names.append("input" + String(k))
            for k in range(len(d.out_shapes)):  # driver-loop: over the program's outputs
                out_names.append("output" + String(k))
        sink.put_field(ResultArray(String("inputs"), MEMBER_I64, 2, len(d.in_shapes), _IO_LAYOUT_WORDS,
                                   _io_layout_rows(d.in_shapes, in_ints, slot[].hs, 0)))
        sink.put_field(ResultArray(String("outputs"), MEMBER_I64, 2, len(d.out_shapes), _IO_LAYOUT_WORDS,
                                   _io_layout_rows(d.out_shapes, out_ints, slot[].hs, len(d.in_shapes))))
        sink.put_field(ResultArray(String("input_names"), 5, 1, len(in_names), 0, _io_layout_names(in_names)))
        sink.put_field(ResultArray(String("output_names"), 5, 1, len(out_names), 0, _io_layout_names(out_names)))
        return
    if query == SESSION_Q_PROGRAM_DESCRIBE:
        # lane parity-nn: the four descriptor attributes of Python's Program, read in place (no program copy)
        ref d = s[].programs[s[]._program_index(pid)]
        var doc = JsonDoc()
        var root = json_add_object(doc)
        json_put(doc, root, "input_shapes", _json_shapes(doc, d.in_shapes))
        json_put(doc, root, "output_shapes", _json_shapes(doc, d.out_shapes))
        var kinds = json_add_array(doc)
        for k in range(len(d.in_kinds)):  # driver-loop: over the program's inputs (descriptors, once per read)
            json_push(doc, kinds, json_add_int(doc, d.in_kinds[k]))
        json_put(doc, root, "input_kinds", kinds)
        var handles = json_add_array(doc)
        for k in range(len(d.params)):  # driver-loop: over the program's parameter handles (once per read)
            json_push(doc, handles, json_add_int(doc, d.params[k]))
        json_put(doc, root, "params", handles)
        sink.put_text("info", _json_text(doc, root))
        return
    if query == SESSION_Q_PROGRAM_INSPECT:
        # inspect(*, optimize=False) (bindings/autograd_program_pyapi_door.mojo:434), as JSON
        var p = s[].program(pid)
        var original_nodes = p.n_nodes()
        var optimization = program_optimize(p, a.truthy(0))
        p = optimization.program.copy()
        var doc = JsonDoc()
        var report = json_add_object(doc)
        json_put(doc, report, "original_nodes", json_add_int(doc, original_nodes))
        json_put(doc, report, "nodes_removed", json_add_int(doc, original_nodes - p.n_nodes()))
        json_put(doc, report, "input_shapes", _json_shapes(doc, p.in_shapes))
        json_put(doc, report, "output_shapes", _json_shapes(doc, p.out_shapes))
        json_put(doc, report, "parameter_shapes", _json_shapes(doc, p.param_shapes))
        json_put(doc, report, "optimization", json_add_string(doc, "structural_pass_pipeline" if a.truthy(0)
                                                             else "none"))
        var rows = json_add_array(doc)
        for k in range(p.n_nodes()):  # driver-loop: over graph node metadata
            var row = json_add_object(doc)
            json_put(doc, row, "node", json_add_int(doc, k))
            json_put(doc, row, "source_node", json_add_int(doc, optimization.source_nodes[k]))
            json_put(doc, row, "value", json_add_int(doc, p.n_in + k))
            json_put(doc, row, "op", json_add_string(doc, program_op_name(p.code[k])))
            json_put(doc, row, "code", json_add_int(doc, p.code[k]))
            var args = json_add_array(doc)
            for j in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over input refs
                json_push(doc, args, json_add_int(doc, p.args[j]))
            var ints = json_add_array(doc)
            for j in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over integer attributes
                json_push(doc, ints, json_add_int(doc, p.ints[j]))
            var floats = json_add_array(doc)
            for j in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over float attributes
                json_push(doc, floats, json_add_float(doc, Float64(p.fs[j])))
            json_put(doc, row, "inputs", args)
            json_put(doc, row, "integers", ints)
            json_put(doc, row, "floats", floats)
            json_push(doc, rows, row)
        json_put(doc, report, "nodes", rows)
        var outputs = json_add_array(doc)
        for k in range(len(p.outs)):  # driver-loop: over output refs
            json_push(doc, outputs, json_add_int(doc, p.outs[k]))
        json_put(doc, report, "outputs", outputs)
        sink.put_text("report", _json_text(doc, report))
        return
    if query == SESSION_Q_PROGRAM_RUN_IF or query == SESSION_Q_PROGRAM_WHILE_LOOP:
        # run_if(condition, otherwise, *arrays, optimize=False); while_loop(*arrays, condition, max_iterations,
        # optimize=False, check_every=None, iteration=False)
        var loop = query == SESSION_Q_PROGRAM_WHILE_LOOP
        var condition = _program_component(a.handle_of(0), slot[].owner, "condition")
        var other = 0
        var limit = 0
        var optimize = False
        var every = 1
        var iteration = False
        if loop:
            limit = a.integer(1, "max_iterations", 0)
            optimize = a.truthy(2)
            every = 0 if a.nil(3) else a.integer(3, "check_every", 1)
            iteration = a.truthy(4)
        else:
            if a.nil(1):
                raise Error("TypeError: a conditional Program operation requires an otherwise Program")
            other = _program_component(a.handle_of(1), slot[].owner, "otherwise")
            optimize = a.truthy(2)
        var plan = control_prepare[E, KIND](sid, pid, condition, other, sid, sid, limit, optimize,
                                            every if loop else 1, iteration)
        var inputs: List[ProgramInput]
        if plan.is_loop and plan.iteration_input:
            inputs = _program_inputs(control_state_view(plan.body), arrays, 0, arrays.count, True, slot[].hs)
        else:
            inputs = _program_inputs(plan.body, arrays, 0, arrays.count, True, slot[].hs)
        var r = control_run[E, KIND](sid, plan, inputs^)
        for k in range(len(r.outputs)):  # driver-loop: over program outputs
            sink.put_field(_output_field(k, r.outputs[k], slot[].hs, plan.body.n_in))
        if plan.is_loop:
            # dst k is the schema's output k (core/schema/nn_session.json while_loop: outputs, iterations, stopped), as
            # every adapter lays its dst block; were dsts 0 and 1, so a caller's iterations word stayed 0 and a dst
            # given for `outputs` would have taken an int (w31-pa, box run 0098, parity_a program row 2)
            sink.put_int(1, "iterations", r.iterations)
            sink.put_int(2, "stopped", 1 if r.stopped else 0)
        return
    if query == SESSION_Q_PROGRAM_DECODE:
        # decode(*arrays, n, state=None, unroll=None, iteration=False) (bindings/autograd_program_control_pyapi_pack
        # .mojo:51); `state` a DICT of state handle -> array: through C the state arrays come after the inputs in the
        # array block, and `state` lists their handles in the same order (an INTEGERS value)
        var n_state = 0 if a.nil(1) else a.count(1)
        var n_inputs = arrays.count - n_state
        if n_state > 0:
            for i in range(n_state):  # driver-loop: over the caller's state tensors
                var h = a.item(1, i, "state handle", 1)
                if not s[].is_state(h):
                    raise Error("ValueError: decode: handle " + String(h) + " is not a state tensor of this session")
                var made = arrays.input(n_inputs + i, "decode state", s[].is_integer(h), True)  # w642 N5
                s[].load_into(h, made[0])
        var unroll = 0 if a.nil(2) else a.integer(2, "unroll", 1)
        var plan = control_prepare[E, KIND](sid, pid, 0, 0, sid, sid, a.integer(0, "n", 0), False, unroll,
                                            a.truthy(3), True)
        var inputs: List[ProgramInput]
        if plan.iteration_input:
            inputs = _program_inputs(control_state_view(plan.body), arrays, 0, n_inputs, True, slot[].hs)
        else:
            inputs = _program_inputs(plan.body, arrays, 0, n_inputs, True, slot[].hs)
        var r = control_run[E, KIND](sid, plan, inputs^)
        for k in range(len(r.outputs)):  # driver-loop: over program outputs
            sink.put_field(_output_field(k, r.outputs[k], slot[].hs, plan.body.n_in))
        sink.put_field(_host_field("tokens", r.history[0]))
        sink.put_int(2, "iterations", r.iterations)  # schema output 2 (decode: outputs, tokens, iterations; row 0)
        return
    if query == SESSION_Q_PROGRAM_VJP_IF or query == SESSION_Q_PROGRAM_VJP_WHILE:
        # vjp_if(condition, otherwise, *arrays, seeds, parameters=None); vjp_while(*arrays, condition,
        # max_iterations, seeds, parameters=None). The seeds are arrays after the inputs (one per output: the
        # array block's tail), `seeds` their count
        var loop = query == SESSION_Q_PROGRAM_VJP_WHILE
        var condition = _program_component(a.handle_of(0), slot[].owner, "condition")
        var other = 0
        var limit = 0
        var params_at = 2
        if loop:
            limit = a.integer(1, "max_iterations", 0)
        else:
            if a.nil(1):
                raise Error("TypeError: a conditional Program operation requires an otherwise Program")
            other = _program_component(a.handle_of(1), slot[].owner, "otherwise")
        var words: List[Int] = [sid, condition, sid, other]
        var plan = control_vjp_prepare[E, KIND](sid, pid, words, limit)
        var n_inputs = plan.body.n_in
        # (no declared ranks: a gradient call answers and takes the captured shapes, its seeds included)
        var prepared = _program_inputs(plan.body, arrays, 0, n_inputs, True, List[Int](), not plan.is_loop)
        var requested = _fit_parameters(a, params_at)
        var st = control_vjp_forward[E, KIND](sid, plan, prepared^, requested[1], requested[0])
        var seed_list = List[ProgramInput]()
        try:
            if arrays.count - n_inputs != len(st.outputs):
                raise Error("ValueError: control VJP needs one seed per output")
            for k in range(len(st.outputs)):  # small-loop(outputs: one seed per program output)
                var made = arrays.input(n_inputs + k, "seed", False, True)  # w642 N5
                seed_list.append(ProgramInput(made[0], made[1], List[Float64](), List[Int64]()))
        except error:
            control_vjp_abort[E, KIND](sid, st^)
            raise error^
        var r = control_vjp_finish[E, KIND](sid, st^, seed_list^)
        for k in range(len(r.values)):  # driver-loop: over program outputs
            sink.put_field(_host_field("output" + String(k), r.values[k]))
        for k in range(len(r.input_gradients)):  # small-loop(inputs: one gradient per program input)
            if r.input_present[k]:
                sink.put_field(_host_field("input_gradient" + String(k), r.input_gradients[k]))
        for k in range(len(r.parameters)):  # small-loop(parameters: one gradient per parameter)
            if r.parameter_present[k]:
                sink.put_field(_host_field("parameter_gradient" + String(r.parameters[k]), r.parameter_gradients[k]))
        # schema outputs 3 and 4 (vjp_while: outputs, input_gradients, parameter_gradients, iterations, stopped)
        sink.put_int(3, "iterations", r.iterations)
        sink.put_int(4, "stopped", 1 if r.stopped else 0)
        return
    if query == SESSION_Q_PROGRAM_FIT or query == SESSION_Q_PROGRAM_FIT_IF:
        _program_fit[E, KIND](slot, s, sid, query, a, arrays, sink)
        return
    if query == SESSION_Q_PROGRAM_SAVE:
        # save(path, *, verify=True) (bindings/autograd_program_save_pyapi_door.mojo:79): no input / output names
        # (an ImportedProgram's names are its importer's: NN2b)
        program_save_verified[E, KIND](sid, pid, a.text(0), List[String](), List[String](),
                                       package_version(), _platform_word(), a.truthy(1))
        return
    if query == SESSION_Q_PROGRAM_SAVE_TRAINING:
        # save_training(path, *, optimizer, source=None)
        var opt = a.integer(1, "optimizer", 1)
        var part = ProgramTrainingSource()
        if not a.nil(2):
            var src = _source_of_handle(a.handle_of(2), "Program.save_training")
            _need_sealed(src[].spec, "a training checkpoint with source=")
            part = batch_source_part_of(src[].spec)
        # lane driver-gaps: a program loaded at a position inside an epoch and not fitted since keeps it in the file
        sink.put_int(0, "bytes", program_training_save_at[E, KIND](sid, pid, opt, a.text(0), part, slot[].array_at))
        return
    if query == SESSION_Q_PROGRAM_SAVE_CONTROL:
        # save_control(path, *, condition, otherwise=None, max_iterations=None, optimizer=None, seed=0)
        var condition = _program_component(a.handle_of(1), slot[].owner, "condition")
        var loop = a.nil(2)
        var other = 0
        var limit = 0
        if loop:
            limit = a.integer(3, "max_iterations", 0)
        else:
            other = _program_component(a.handle_of(2), slot[].owner, "otherwise")
        var optimizer = 0 if a.nil(4) else a.integer(4, "optimizer", 1)
        sink.put_int(0, "bytes", control_save[E, KIND](sid, sid, pid, sid, condition, loop, 0 if loop else sid, other,
                                                       not a.nil(3), limit, a.text(0), optimizer, a.seed64(5, "seed")))
        return
    raise Error("NotImplementedError: mojolearn core: Program method number " + String(query)
        + " is not offered through the C functions; call one of the Program methods the library's manifest lists")


def _json_shapes(mut doc: JsonDoc, shapes: List[ShapeN]) -> Int:
    var out = json_add_array(doc)
    for k in range(len(shapes)):  # small-loop(shapes: a program's inputs or outputs)
        var d = json_add_array(doc)
        for j in range(shapes[k].ndim):  # small-loop(a tensor's rank, at most 8)
            json_push(doc, d, json_add_int(doc, shapes[k].d[j]))
        json_push(doc, out, d)
    return out


def _fit_grad_scaler(handle: Int) raises -> Int:
    """lane mixed-precision2: Program.fit's grad_scaler value: the address of an ENABLED nn.GradScaler's state
    (autograd/amp_scaler.mojo THE REGISTRY), 0 for a disabled one (torch's pass-through); anything else refused."""
    var address = 0
    if handle != 0:
        address = amp_scaler_at(member_state_find(handle)[].state)
    if address == 0:
        raise Error("TypeError: Program.fit(grad_scaler=) takes a mojolearn.nn.GradScaler")
    if not MutPointer[AmpScaler, MutUntrackedOrigin](unsafe_from_address=address)[].enabled:
        return 0
    return address


def _program_fit[E: Exec & Movable & Deinitable, KIND: Int](
    slot: _SlotPtr, s: Pointer[OpsSession[E], MutUntrackedOrigin], sid: Int, query: Int, a: SessionArgs,
    arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """Program.fit (*arrays, targets, optimizer, parameters, loss, epochs, batch_size, shuffle, seed, huber_delta,
    tol, n_iter_no_change, source, steps, schedule, validation, validation_targets, validation_program,
    check_val_every_n_epoch) and fit_if (condition, otherwise, *arrays, targets, optimizer, parameters, loss, epochs,
    batch_size, shuffle, seed, huber_delta, tol, n_iter_no_change): bindings/autograd_program_public_dispatch_pyapi_
    pack.mojo's FIT branch and bindings/autograd_program_pyapi_door.mojo `ops_program_fit_native_py` /
    `_extras_py` / `_source_py` over typed values. The finals hold the keyword parameters (fit: 0 optimizer,
    1 parameters, 2 loss, 3 epochs, 4 batch_size, 5 shuffle, 6 seed, 7 huber_delta, 8 tol, 9 n_iter_no_change,
    10 source, 11 steps, 12 schedule, 13 validation (its array count: C has no list of arrays as a value),
    14 validation_program, 15 check_val_every_n_epoch, 16 targets given (a bool: the array after the inputs);
    fit_if: 0 condition, 1 otherwise, then the fit's 0 .. 9 shifted by two, 12 targets given). The array block:
    the inputs, then targets when given, then the validation inputs, then validation_targets when given. The
    attributes `loss_curve_`, `n_iter_`, `branch_counts_`, `validation_curve_` are kept on the state."""
    var pid = slot[].pid
    var p = s[].program(pid)
    var if_form = query == SESSION_Q_PROGRAM_FIT_IF
    var o = 2 if if_form else 0
    var condition = 0
    var otherwise = 0
    if if_form:
        condition = _program_component(a.handle_of(0), slot[].owner, "condition")
        otherwise = _program_component(a.handle_of(1), slot[].owner, "otherwise")
    if not a.is_text(o + 2):
        raise Error("TypeError: Program loss requires an exact native string")
    var kind = program_fit_loss_kind(a.text(o + 2))
    var targets_given = a.truthy(12 if if_form else 16)
    var count = a.integer(o + 3, "epochs", 1)
    var opt = a.integer(o + 0, "optimizer", 1)
    var explicit = _fit_parameters(a, o + 1)
    var tol_given = not a.nil(o + 8)
    var streamed = (not if_form) and not a.nil(10)
    # lane mixed-precision2: grad_scaler (fit's final 19, after lane dist-train's 17 and 18; fit_if takes none): an
    # enabled nn.GradScaler's state, the loop's SCALED instance (a disabled scaler passes through: the plain fit)
    var scaler_address = 0
    if not if_form and not a.nil(19):
        scaler_address = _fit_grad_scaler(a.handle_of(19))
        if scaler_address != 0 and (streamed or tol_given or not a.nil(12) or a.integer(13, "validation", 0) > 0):
            raise Error("NotImplementedError: Program.fit(grad_scaler=) trains arrays without source=, tol=, "
                        + "schedule= or validation=")
    var curve = List[Float32](length=count, fill=Float32(0))
    if streamed:
        # ops_program_fit_source_py (bindings/autograd_program_pyapi_door.mojo:655)
        if not a.nil(12) or a.integer(13, "validation", 0) > 0:
            raise Error("ValueError: Program.fit(source=) does not take schedule= or validation=")
        if arrays.count != 0:
            raise Error("ValueError: Program.fit(source=) takes no arrays: the source supplies every input")
        if targets_given:
            raise Error("ValueError: Program.fit(source=) takes its targets from the source (target='targets'); omit targets")
        if tol_given:
            raise Error("ValueError: Program.fit(source=) does not take tol: pass tol=None")
        var max_steps = 0 if a.nil(11) else a.integer(11, "steps", 1)
        var params = program_fit_parameters[E, KIND](sid, pid, otherwise, explicit[0], explicit[1])
        var source = _source_of_handle(a.handle_of(10), "Program.fit(source=)")
        var fit_batch = a.integer(4, "batch_size", 1)
        if fit_batch != 32 and fit_batch != source[].spec.batch:
            raise Error("ValueError: Program.fit(source=) trains the source's batches (BatchSource(batch_size="
                        + String(source[].spec.batch) + ")); omit batch_size or open the source with batch_size="
                        + String(fit_batch))
        if not a.truthy(5) and source[].spec.shuffle:
            raise Error("ValueError: Program.fit(source=) trains in the source's order (BatchSource(shuffle=True)); "
                        + "omit shuffle or open the source with shuffle=False")
        var fit_seed = a.seed64(6, "seed")
        if fit_seed != 0 and fit_seed != source[].spec.seed:
            raise Error("ValueError: Program.fit(source=) draws its order from the source's seed (BatchSource(seed="
                        + String(source[].spec.seed) + ")); omit seed or open the source with that seed")
        var src = _source_open(source)
        # lane dist-train (2026-12-07): fit(source=, checkpoint_every=k, checkpoint_path=p) (finals 17, 18): the same
        # fit in chunks of k batches, save_training's file written after each (the source's consumed position with
        # its binding words: Session.load_training and fit(source=) continue at the next batch, no step lost or
        # repeated). Each chunk is one program_fit_source call over the rest of the run (the streamed instance's own
        # cap, `max_steps`); its iterations' loss words are appended in order. Nothing changes without the keyword.
        var every = 0 if a.nil(17) else a.integer(17, "checkpoint_every", 1)
        if every > 0:
            var path = a.text(18)
            if path.byte_length() == 0:
                raise Error("ValueError: Program.fit: checkpoint_every needs checkpoint_path, the file each period "
                            + "replaces")
            _need_sealed(source[].spec, "a training checkpoint with source=")
            var delta = a.f32(7, "huber_delta")
            var nb = src[].n_batches
            var at = src[].pending()
            var end_epoch = at[0] + count
            var words = List[Float32]()
            var ran = 0
            var taken = 0
            while True:  # driver-loop: over the checkpoint periods (each a program_fit_source call)
                at = src[].pending()
                var left = end_epoch - at[0]
                var cap = every
                if max_steps > 0:
                    cap = min(every, max_steps - taken)
                if left <= 0 or cap <= 0:
                    break
                var part = List[Float32](length=left, fill=Float32(0))
                var r = program_fit_source[E, KIND](sid, pid, src[], kind, delta, opt, params, left, cap,
                                                    FP(unsafe_from_address=Int(part.unsafe_ptr())), 0, 0)
                for k in range(r.branches[2]):  # driver-loop: over this period's loss words
                    words.append(part[k])
                ran += r.branches[2]
                var moved = (r.epoch - at[0]) * nb + r.consumed - at[1]
                taken += moved
                source[].spec.epoch = r.epoch
                source[].spec.consumed = r.consumed
                _ = program_training_save[E, KIND](sid, pid, opt, path, batch_source_part_of(source[].spec))
                if moved <= 0:
                    # audit-dist (2026-12-07): a period that consumed no batch (a source with no batches) would
                    # repeat forever, rewriting the file each time; the position cannot move, so the fit ends here
                    break
            _fit_kept(slot, words, ran, False, 0, 0)
            _fit_out(slot, sink)
            return
        var result = program_fit_source[E, KIND](sid, pid, src[], kind, a.f32(7, "huber_delta"), opt, params, count,
                                                 max_steps, FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0)
        source[].spec.epoch = result.epoch
        source[].spec.consumed = result.consumed
        _fit_kept(slot, curve, result.branches[2], False, 0, 0)
        _fit_out(slot, sink)
        return
    if not a.nil(11) and not if_form:
        raise Error("ValueError: Program.fit steps applies to a source (source=)")
    # lane driver-gaps (2026-12-08): fit(arrays, checkpoint_every=k, checkpoint_path=p) (finals 17, 18): the
    # training checkpoint (save_training's file, THE ARRAY POSITION: autograd/program_training_checkpoint.mojo) every
    # k batches, at a batch boundary, written from inside the loop (the PERIODIC instance, autograd/program_runtime.
    # mojo); Session.load_training and fit on the same arrays continue at the next batch, no step lost or repeated
    var every = 0
    var ck_path = String("")
    if not if_form and not a.nil(17):
        every = a.integer(17, "checkpoint_every", 1)
        ck_path = a.text(18)
        if ck_path.byte_length() == 0:
            raise Error("ValueError: Program.fit: checkpoint_every needs checkpoint_path, the file each period "
                        + "replaces")
        if tol_given or scaler_address != 0 or not a.nil(12) or a.integer(13, "validation", 0) > 0:
            raise Error("ValueError: Program.fit(checkpoint_every=) on arrays takes no tol= (a stop may undo epochs "
                        + "after a checkpoint), grad_scaler=, schedule= or validation=")
    if (kind == 0) == targets_given:
        raise Error("ValueError: omit targets only when loss='output'")
    var tol = Float32(0)
    var patience = 0
    if tol_given:
        tol = a.f32(o + 8, "tol")
        patience = a.integer(o + 9, "n_iter_no_change", 1)
    var batch = a.integer(o + 4, "batch_size", 1)
    var seed_word = a.seed64(o + 6, "seed")
    var n_in = p.n_in
    var owners = _program_inputs(p, arrays, 0, n_in, True, List[Int]())
    var target_owners = List[ProgramInput]()
    var at = n_in
    if kind != 0:
        var made = arrays.input(at, "targets", False)
        target_owners.append(ProgramInput(made[0], made[1], List[Float64](), List[Int64]()))
        at += 1
    var extras_wanted = (not if_form) and (not a.nil(12) or a.integer(13, "validation", 0) > 0)
    # lane driver-gaps: a program loaded from a checkpoint taken inside an epoch continues at its batch (one Bool
    # test a fit for every other program); the position is used once
    var array_first = 0
    if slot[].array_at.present:
        if if_form or extras_wanted or scaler_address != 0:
            raise Error("ValueError: Program.fit continues a checkpoint taken inside an epoch as a plain fit on "
                        + "arrays: no condition, schedule=, validation= or grad_scaler=")
        var rows = owners[0].shape.d[0] if len(owners) > 0 else 0
        slot[].array_at.refuse(rows, batch, a.truthy(o + 5), seed_word, _optimizer_epoch[E](s, opt))
        array_first = slot[].array_at.batch
    if not extras_wanted:
        var params = program_fit_parameters[E, KIND](sid, pid, otherwise, explicit[0], explicit[1])
        var period = ProgramFitPeriod()
        var period_at = 0
        if every > 0:
            period.call.append(_program_period_write[E, KIND])
            period.every = every
            period.sid = sid
            period.pid = pid
            period.optimizer = opt
            period.path = ck_path.copy()
            period.rows = owners[0].shape.d[0] if len(owners) > 0 else 0
            period.batch_size = batch
            period.shuffle = a.truthy(o + 5)
            period.seed = seed_word
            period_at = Int(Pointer(to=period))
        var branches = program_fit_native[E, KIND](sid, pid, owners^, target_owners^, kind, a.f32(o + 7,
            "huber_delta"), opt, params, count, batch, a.truthy(o + 5), seed_word,
            FP(unsafe_from_address=Int(curve.unsafe_ptr())), condition, otherwise, tol, patience, scaler_address,
            period_at, array_first)
        _ = period.written  # read through its address by the loop's periods
        slot[].array_at = ProgramArrayPosition()  # the position was continued (lane driver-gaps)
        _fit_kept(slot, curve, branches[2], if_form, branches[0], branches[1])
        _fit_out(slot, sink)
        return
    # ops_program_fit_extras_py (bindings/autograd_program_pyapi_door.mojo:559): schedule and / or validation
    var params = program_fit_parameters[E, KIND](sid, pid, 0, explicit[0], explicit[1])
    var extras = FitExtras()
    if not a.nil(12):
        if a.count(12) != 5:
            raise Error("ValueError: Program.fit schedule must be (parameter, start, end, warmup, 'epoch' or 'step')")
        # the schedule (parameter, start, end, warmup, unit): a NUMBERS value of four numbers and the unit's code
        # (0 'epoch', 1 'step') as its fifth: a C tuple holds numbers only
        var text = String("TypeError: schedule values must be numbers")
        extras.schedule_param = a.item(12, 0, "schedule parameter", 1)
        extras.schedule_start = a.real_item(12, 1, text)
        extras.schedule_end = a.real_item(12, 2, text)
        extras.schedule_warmup = a.item(12, 3, "schedule warmup", 0)
        var unit = a.item(12, 4, "schedule unit", 0)
        if unit != 0 and unit != 1:
            raise Error("ValueError: Program.fit schedule unit must be 'epoch' or 'step'")
        extras.schedule_steps = unit == 1
        if not explicit[0]:
            var kept = List[Int]()
            for k in range(len(params)):  # small-loop(params: the program's parameter handles): admission, no data
                if params[k] != extras.schedule_param:
                    kept.append(params[k])
            params = kept^
    var val_owners = List[ProgramInput]()
    var val_target_owners = List[ProgramInput]()
    var val_curve = List[Float32]()
    var has_validation = a.integer(13, "validation", 0) > 0
    if has_validation:
        val_owners = _program_inputs(p, arrays, at, a.integer(13, "validation", 0), True, List[Int]())
        at += n_in
        if kind != 0:
            if at >= arrays.count:
                raise Error("ValueError: Program.fit validation with a named loss needs validation_targets")
            var made = arrays.input(at, "validation_targets", False)
            val_target_owners.append(ProgramInput(made[0], made[1], List[Float64](), List[Int64]()))
        extras.val_program = 0 if a.nil(14) else _program_component(a.handle_of(14), slot[].owner,
                                                                     "validation_program")
        extras.val_every = a.integer(15, "check_val_every_n_epoch", 1)
        val_curve = List[Float32](length=count, fill=Float32(0))
        extras.val_curve = Int(val_curve.unsafe_ptr())
    var ran = program_fit_extras[E, KIND](sid, pid, owners^, target_owners^, val_owners^, val_target_owners^, kind,
        a.f32(7, "huber_delta"), opt, params, count, batch, a.truthy(5), seed_word,
        FP(unsafe_from_address=Int(curve.unsafe_ptr())), tol, patience, extras)
    _fit_kept(slot, curve, ran[2], False, 0, 0)
    if has_validation:
        slot[].has_validation = True
        slot[].validation_curve.clear()
        for k in range(ran[2]):  # small-loop(the epochs run: one word each, PACK)
            slot[].validation_curve.append(Float64(val_curve[k]))
    _fit_out(slot, sink)
    _ = len(val_curve)  # written by the fit through extras.val_curve


def _optimizer_epoch[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], optimizer: Int
) raises -> Int:
    """Lane driver-gaps: the optimizer's schedule epoch (the epoch whose row order a fit on arrays draws)."""
    return s[].opts[s[]._opt_index(optimizer)].epoch


def _program_period_write[E: Exec & Movable & Deinitable, KIND: Int](address: Int) abi("C") -> Int:
    """Lane driver-gaps: Program.fit(arrays, checkpoint_every=)'s writer (autograd/program_runtime.mojo
    ProgramFitPeriod): save_training's one builder with THE ARRAY POSITION the loop set (batch 0: an epoch
    boundary, no position). 0 written; 1 refused, the words in the period's `error`."""
    var per = Pointer[ProgramFitPeriod, MutUntrackedOrigin](unsafe_from_address=address)
    try:
        var position = ProgramArrayPosition()
        if per[].batch > 0:
            position.present = True
            position.epoch = per[].epoch
            position.batch = per[].batch
            position.rows = per[].rows
            position.batch_size = per[].batch_size
            position.shuffle = per[].shuffle
            position.seed = per[].seed
        var no_source = ProgramTrainingSource()
        _ = program_training_save_at[E, KIND](per[].sid, per[].pid, per[].optimizer, per[].path, no_source,
                                              position)
        per[].written += 1
        return 0
    except error:
        per[].error = String(error)
        return 1


def _fit_kept(slot: _SlotPtr, curve: List[Float32], ran: Int, branches: Bool, yes: Int, no: Int):
    """The fit's attributes on the state: `loss_curve_` (the epochs that ran), `n_iter_`, `branch_counts_`."""
    slot[].loss_curve.clear()
    for k in range(ran):  # small-loop(the epochs run: one word each, PACK)
        slot[].loss_curve.append(Float64(curve[k]))
    slot[].n_iter = ran
    slot[].has_branches = branches
    slot[].branch_true = yes
    slot[].branch_false = no
    slot[].has_validation = False
    slot[].fitted = True


def _fit_out(slot: _SlotPtr, sink: SessionSink) raises:
    """Program.fit returns the Program (C55 "self"); its curve also as RESULT fields for one-call readers."""
    var data = List[UInt8](length=8 * len(slot[].loss_curve), fill=0)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(slot[].loss_curve)):  # small-loop(the epochs run, PACK)
        dst[unsafe_offset=k] = slot[].loss_curve[k]
    sink.put_field(ResultArray("loss_curve_", 1, 1, len(slot[].loss_curve), 0, data^))
    sink.put_int(0, "n_iter_", slot[].n_iter)


# ---------------------------------------------------------------- BatchSource


def _need_sealed(spec: BatchSourceSpec, who: String) raises:
    """bindings/batch_source_pyapi_door.mojo `_need_sealed`."""
    if not spec.sealed:
        raise Error("ValueError: " + who + ": the shard index under " + spec.path + " records no content digest, "
                    + "so a resume could not tell these shards from other data of the same shape; call "
                    + "BatchSource.seal(path) once after writing the shards, then open the source again")


def _reposition(slot: _SlotPtr, epoch: Int, consumed: Int):
    """A position set from outside a fit: the opened source dropped, rebuilt once at the next fit."""
    _source_drop(slot)
    slot[].spec.epoch = epoch
    slot[].spec.consumed = consumed


def _source_drop(slot: _SlotPtr):
    if slot[].src != 0:
        var p = Pointer[BatchSource, MutUntrackedOrigin](unsafe_from_address=slot[].src)
        p[].release_descriptors()
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        slot[].src = 0


def _source_open(slot: _SlotPtr) raises -> Pointer[BatchSource, MutUntrackedOrigin]:
    """The kept opened source (the Python handle's `_owner`): reused while it stands at the slot's position, else
    opened once from the words and kept (bindings/batch_source_pyapi_door.mojo `batch_source_hold`)."""
    if slot[].src != 0:
        var held = Pointer[BatchSource, MutUntrackedOrigin](unsafe_from_address=slot[].src)
        if held[].epoch == slot[].spec.epoch and held[].consumed == slot[].spec.consumed:
            return held
        _source_drop(slot)
    var p = unsafe_alloc[BatchSource](1)
    p.unsafe_write(batch_source_open(slot[].spec.copy()))
    slot[].src = Int(p)
    return Pointer[BatchSource, MutUntrackedOrigin](unsafe_from_address=Int(p))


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
    A DistributedProgram / PartitionedProgram: owned_export (its `state` call's gather, once per state change). A
    freed or closed program, a closed session or a program without parameters answers AttributeError (the digest
    skips it). Once per attribute read; never on run / fit / step."""
    var block = call[].block
    var kind = slot[].kind
    if kind == OWNED_KIND_DISTRIBUTED or kind == OWNED_KIND_PARTITIONED:
        if slot[].pid == 0:
            raise Error("AttributeError: this " + owned_class_name(kind) + " is closed: it has no fitted state")
        call[].dst = owned_export(kind, slot[].pid, block, slot[].exported)
        return
    if (block >= PROGRAM_BLOCK_TENSORS and (block - PROGRAM_BLOCK_TENSORS) % 3 != 0) or (
            not program_graph_block(block) and block != MEMBER_BLOCK_SCALARS and block < PROGRAM_BLOCK_TENSORS):
        call[].block = -1  # the optimizer words, counters and moments are the owned programs' (none here)
        return
    if slot[].pid == 0:
        raise Error("AttributeError: this " + _class_name(kind) + " was freed: it has no graph or parameters")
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


def session_member_graph_adopt(reader: Int, source: String) raises -> Int:
    """A GraphIR state (kind 3) over the OPEN reader handle `reader` (autograd/import_reader.mojo `onnx_read`, opened
    and checked by lane NN2b2's importers.onnx.read entry), its metadata walked once into the state's attribute blocks
    (autograd/session_graph.mojo `graph_blocks_of`); the state owns the handle from here and closes it at its free
    (a refusal here closes it too). The entry returns the MEMBER handle; the C library mints it as a state of family 62
    (core/member_state_ops.mojo `member_state_output_mint`, contract A5). Once per read."""
    var made = SessionSlot()
    made.kind = SESSION_KIND_GRAPH
    try:
        var g = graph_blocks_of(reader, source)
        made.opset = g.opset
        swap(made.graph_texts, g.texts)  # swap, not a field move: the aggregate stays whole (AGENTS.md part 6)
        swap(made.buffers, g.buffers)
        swap(made.buffer_sizes, g.sizes)
    except error:
        try:
            onnx_close(reader)
        except:
            pass
        raise error^
    made.reader = reader
    made.source = source  # lane nn2b2's import_model(source=graph) / verify_catalog_entry read it back
    return _STORE.mint(made^)


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   a BatchSource   one part, int64 [the shards' fingerprint, epoch, records consumed]: the position its next fit starts at
#   a Session       its settings while nothing was made in it. One that holds tensors, programs or optimizers is refused in
#                   words: they are words of its device, with their own files (Program.save, save_state)
#   a Program, an ImportedProgram, a DistributedProgram, a PartitionedProgram, a GraphIR   refused in words: each lives in
#                   the session or reader that made it and has a file of its own. Their blob was written, and refused only
#                   at the load ("is not made by its constructor")


def _export_saved[E: Exec & Movable & Deinitable](slot: _SlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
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
               "write it with save(path) and load it into a session with "
               + ("Session.load_distributed or Session.load_partitioned" if kind == OWNED_KIND_DISTRIBUTED
                  or kind == OWNED_KIND_PARTITIONED else "Session.load_program"))))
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
        elif (slot[].kind == SESSION_KIND_PROGRAM or slot[].kind == SESSION_KIND_IMPORTED) and slot[].pid != 0:
            try:
                var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(slot[].owner))
                if owner[].addr != 0:
                    var o = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=owner[].addr)
                    o[].program_free(slot[].pid)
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
                owned_close(slot[].kind, slot[].pid)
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
            _export_saved[E](slot, call)
        else:
            _session_export[E](slot, call)
        return 0
    if parts:
        _import_saved(slot, call)
        return 0
    var a = SessionArgs(call[].values, call[].value_count)
    var arrays = SessionArrays(call[].arrays, call[].array_count, call[].array_ranks, call[].array_shapes,
                               call[].array_dtypes)
    arrays.keys = call[].array_keys
    var sink = SessionSink(call[].dsts, call[].dst_count, call[].dst_ranks, call[].dst_shapes, call[].dst_dtypes,
                           call[].result_sink)
    var query = call[].block
    if query > 10000:
        # a Python alias with its own parameter names (repeat -> tile, fft2 .. irfft2 -> fftn .. irfftn: ops.py
        # 2934, 3456-3510): the schema gives it 10000 + the door's code so its view keeps its own names; the
        # operation is the one of that code
        query -= 10000
    if (slot[].kind == SESSION_KIND_PROGRAM and (query == OWNED_Q_DISTRIBUTE or query == OWNED_Q_PARTITION)) or (
            slot[].kind == SESSION_KIND_SESSION and (query == OWNED_Q_LOAD_DISTRIBUTED or query == OWNED_Q_LOAD_PARTITIONED)):
        # lane P1c2: the makes of DistributedProgram / PartitionedProgram
        _owned_make(slot, call[].state, query, a, sink)
    elif slot[].kind == OWNED_KIND_DISTRIBUTED or slot[].kind == OWNED_KIND_PARTITIONED:
        if slot[].pid == 0:
            raise Error("ValueError: this " + owned_class_name(slot[].kind) + " is closed")
        slot[].exported.ready = False  # rt4r2-rest: a method may change the state: the next export gathers again
        owned_method(slot[].kind, slot[].pid, query, a, arrays, sink)
        if query == OWNED_Q_CLOSE:
            slot[].pid = 0
    elif slot[].kind == SESSION_KIND_SESSION:
        _session_method[E, KIND](slot, call[].state, query, a, arrays, sink)
    # (Deleted, audit w683a (AGENTS.md "No duplicates"): ImportedProgram.io (query 2020), the inputs and outputs as a JSON
    # document, a second description of what io_layout (query 2022, SESSION_Q_PROGRAM_IO_LAYOUT) answers as typed rows
    # and TEXT names that every language reads without a JSON parser. Python's `inputs` / `outputs` attributes are built
    # from io_layout (the schema row's python_layout_attributes). The JSON text stays the slot's own (`slot[].io`), read
    # by `_io_names` only.)
    elif slot[].kind == SESSION_KIND_GRAPH:
        _graph_method(slot, query, a, sink)
    elif slot[].kind == SESSION_KIND_PROGRAM or slot[].kind == SESSION_KIND_IMPORTED:
        _program_method[E, KIND](slot, query, a, arrays, sink)
    elif slot[].kind == SESSION_KIND_BATCH_SOURCE:
        _source_method(slot, query, a, sink)
    else:
        _graph_method(slot, query, a, sink)
    call[].value = sink.value
    call[].out_state = sink.out_state
    call[].out_state_kind = sink.out_state_kind
    # lane nn1b (WIRING W1): the later NEW states of the call (load_control), read by the core's mint after it
    call[].out_states = sink.more_states
    call[].out_state_count = sink.more_count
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


def session_member_program_new(session_state: Int, pid: Int, kind: Int) raises -> Int:
    """A Program (kind 4) or ImportedProgram (kind 2) state over program `pid` of the session whose MEMBER handle is
    `session_state`: for a function that makes one (`mojolearn.import_model`, lane NN2b) and returns it as a "state"
    output (C55). The caller wraps the handle into a C state of family 62 holding the session (C53 keep)."""
    if kind != SESSION_KIND_PROGRAM and kind != SESSION_KIND_IMPORTED:
        raise Error("RuntimeError: mojolearn core: a session program state is kind 2 or 4, got " + String(kind))
    var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(session_state))
    if owner[].kind != SESSION_KIND_SESSION or owner[].addr == 0:
        raise Error("ValueError: this session is closed")
    var made = SessionSlot()
    made.kind = kind
    made.owner = session_state
    made.pid = pid
    return _STORE.mint(made^)


# ---------------------------------------------------------------- import_model and importers.onnx.read (lane nn2b2)
# bindings/autograd_import_frontend_pyapi_door.mojo `_import` and bindings/autograd_reader_frontend_pyapi_door.mojo
# `reader_read` in core: the states they make are this family's ImportedProgram (kind 2) and GraphIR (kind 3), minted
# by the function entry (autograd/import_entry_nn2b2.mojo) as C states. Once per call; the import and the reader are
# the core's own (autograd/import_lower.mojo onnx_import_file / onnx_import, autograd/import_reader.mojo onnx_read).

# (Deleted, audit w683a: `_Q_IMPORTED_IO` 2020, ImportedProgram.io: replaced by io_layout, query 2022.)


def _dims_json(mut doc: JsonDoc, dims: List[Int]) -> Int:
    var arr = json_add_array(doc)
    for k in range(len(dims)):  # small-loop(a shape's axes)
        json_push(doc, arr, json_add_int(doc, dims[k]))
    return arr


def session_member_import[E: Exec & Movable & Deinitable, KIND: Int](
    path: String, model: Span[UInt8, ImmUntrackedOrigin], given: Bool, reader: Int, label: String,
    names: List[String], dims: List[Int],
) raises -> Int:
    """`import_model(source, *, shapes)`: a session of this column (Session(record=False), its own: the program owns
    it), the import, the ImportedProgram's member handle. `reader` a GraphIR's reader handle; 0: the model is `model`,
    a view of the caller's own bytes (`given`: lent for this call, nothing of them kept), or the file at `path`."""
    var made_session = SessionSlot()
    made_session.kind = SESSION_KIND_SESSION
    made_session.record = False
    made_session.sid = _open_session(False)
    made_session.addr = Int(ops_session[E, KIND](made_session.sid))
    var sid = made_session.sid
    var session_state = _STORE.mint(made_session^)
    try:
        var source = label if label.byte_length() > 0 else path
        var r: OnnxImport
        if reader != 0:
            r = onnx_import[E, KIND](reader, sid, names, dims, onnx_buffers(reader), source)
        elif given:
            r = onnx_import_bytes[E, KIND](model, String(""), sid, names, dims, source)
        else:
            r = onnx_import_file[E, KIND](path, sid, names, dims, source)
        import_refusal(r, source)
        var doc = JsonDoc()
        var root = json_add_object(doc)
        var ins = json_add_array(doc)
        for q in range(len(r.in_names)):  # driver-loop: over the graph's inputs (descriptors, once)
            var item = json_add_array(doc)
            json_push(doc, item, json_add_string(doc, r.in_names[q]))
            json_push(doc, item, _dims_json(doc, r.in_dims[q]))
            json_push(doc, item, json_add_string(doc, r.in_dtypes[q]))
            json_push(doc, ins, item)
        var outs = json_add_array(doc)
        for q in range(len(r.out_names)):  # driver-loop: over the graph's outputs (descriptors, once)
            var item = json_add_array(doc)
            json_push(doc, item, json_add_string(doc, r.out_names[q]))
            json_push(doc, item, _dims_json(doc, r.out_dims[q]))
            json_push(doc, item, json_add_string(doc, String("int32") if r.out_int32[q] != 0 else String("float32")))
            json_push(doc, outs, item)
        json_put(doc, root, "inputs", ins)
        json_put(doc, root, "outputs", outs)
        var program = SessionSlot()
        program.kind = SESSION_KIND_IMPORTED
        program.owner = session_state
        program.pid = r.pid
        program.owns_owner = True
        program.io = _json_text(doc, root)
        # audit deleted-doors-audit: the outputs declared int32 (1) in the slot's `ints` (a Session's scratch, unused
        # by a program slot), made once here and read by every run (`_program_execute`'s int_outs): no per-run parse
        for q in range(len(r.out_names)):  # driver-loop: over the graph's outputs (descriptors, once)
            program.ints.append(1 if r.out_int32[q] != 0 else 0)
        # lane w979: the declared ranks, made once here and read by every run (`_program_execute`'s ranks) and io_layout
        program.hs = imported_ranks(r.in_dims, r.out_dims)
        return _STORE.mint(program^)
    except error:
        try:
            var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(session_state))
            owner[].addr = 0
            ops_session_close[E, KIND](sid)
            _ = _STORE.release(session_state)
        except:
            pass  # the first refusal is raised
        raise error^


def session_member_graph_new(path: String) raises -> Int:
    """`importers.onnx.read(path)`: the reader's handle in a GraphIR slot (the file's bytes stay under it). The
    reader's refusals in the door's words (autograd/import_refusal.mojo `onnx_reader_refusal`: statuses 1-4 as the
    import's; 5 the problems as importers.UnsupportedModel, lane parity-tests)."""
    var h = onnx_read(path)
    try:
        onnx_reader_refusal(h, path)
    except error:
        onnx_close(h)
        raise error^
    # integ2: one GraphIR mechanism, lane nn1b's adopted reader (attribute blocks built once; closes h on a refusal)
    return session_member_graph_adopt(h, path)


def session_member_graph_info(handle: Int) raises -> Tuple[Int, String]:
    """(the reader handle, the source path) of a GraphIR C state (`import_model(source=graph)`,
    `verify_catalog_entry(source=graph)`); another state is refused in the door's words."""
    var entry = member_state_find(handle)
    if entry[].family != SESSION_FAMILY:
        raise Error("TypeError: import_model requires a graph returned by the native ONNX reader")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(entry[].state))
    if slot[].kind != SESSION_KIND_GRAPH or slot[].reader == 0:
        raise Error("TypeError: import_model requires a graph returned by the native ONNX reader")
    return (slot[].reader, slot[].source.copy())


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
