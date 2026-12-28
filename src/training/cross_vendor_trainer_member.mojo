# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# TOMBSTONE: ParallelByteLanguageModelTrainer (NO_DUPLICATES P4: merged into LanguageModelTrainer(devices=), its cell kept here) deleted 2026-12-20 by lane/w540-p4@2e19b39666; code recoverable at d0395fab68.
# Restore: git apply ~/mojolearn-evidence/w540-p4/PARALLEL_HOLDERS_AND_BYTE_TRAINER.patch onto lane/w540-p4@2e19b39666 (the orchestrator moves it to the patch store); record in docs/TOMBSTONES.md.
"""THE TRAINING CELL OF LanguageModelTrainer(devices=) AND THE CROSS_VENDOR FAMILY'S WORKER (lane P1c2, 2026-12-07;
p1c-RESULT.md "the follow-up design", taken): the multi-device trainer of bindings/mojolearn/parallel_training.py and
`cross_vendor.Worker` (kind 3) of bindings/mojolearn/cross_vendor.py as states of the C library, with no Python object
and no table a Python image publishes. LANE w540-p4 (NO_DUPLICATES P4, 2026-12-20): the class
the retired multi-device byte LM trainer class (CROSS_VENDOR kind 4) is gone, with no alias: its cell is now held by a
LanguageModelTrainer made with `devices` (training/byte_lm_member.mojo `LmTrainerCell.parallel`, built once from the
trainer's own state at its construction, freed with it), reached through training/byte_parallel_entry.mojo; the
base trainer's train_step, state_dict, export_gradients and close call the caller-buffer forms
`cross_trainer_step_into`, `cross_trainer_state_into`, `cross_trainer_gradients_into` and query 55, and the
trainer's devices-only methods are the queries below. core/cross_vendor_member.mojo owns the Worker's store and its
entry; a Worker's `trainer` is a LanguageModelTrainer state whose cell it asks through
training/seam_byte_lm_state.mojo `byte_lm_parallel_cell`. This file imports nothing of either member, so no cycle.

ONE BODY. The trainer is the door's (bindings/parallel_byte_native_door.mojo) RUN: the typed session
`ParallelByteSession` and every `parallel_session_*` operation of core/parallel_byte_native_run.mojo, executed through
the schedule descriptor table `byte_lm_schedule_v1` (training/byte_lm_door_run.mojo) over the schedule session
`ByteScheduleSession` it opens: the same entry the GPU byte-LM image exports to the door, so the same kernels and the
same bits. Only the door's Python UNPACK / PACK is replaced: the state comes from a LanguageModelTrainer state of this
library (lane LM2's family 71: the C form of `LanguageModelTrainer.state_dict()` is the trainer itself, read once at
construction; lane w540-p4: the parallel checkpoint file of the old class's `checkpoint()` and its `from_checkpoint`
are gone, the base trainer's own checkpoints serve), and the answers are RESULT fields or the caller's buffers
instead of dicts and Arrays. The Worker is the door's RUN too: core/cross_vendor_native_run.mojo
`cross_worker_begin` / `_hello` / `_receive` / `_command` / `_reply` / `_host_fold_with` / `_end` over
core/cross_vendor_socket_run.mojo's sockets; its commit PACK (the event, the configured expectation's refusal, the
checkpoint archive and the log line) is written here in the door's order and words (`cross_vendor_commit`).

THE COLUMN. The cooperative sessions live in the GPU byte-LM code (training/byte_lm_door_run.mojo): a GPU library makes
the schedule session and its descriptor record at construction (no device work: the session is lazy until OPEN) and
holds the device's work lock around each session call (the record's `work` word, resolved ONCE at construction:
`device_work_at`), never around a whole run. The CPU library constructs the same states and refuses at the first
operation that needs the session in the door's by-design words (`cross_trainer_open`): "no CPU implementation of the
cooperative multi-GPU driver ...". Every device call sits under `comptime if not MEMBER_ROUTE_COLUMN_HOST`.
Lane w57-trainer (2026-12-13): this module names the cooperative sessions only through their two entries (the schedule
table and the session's cell: training/seam_byte_schedule.mojo), asked ONCE at construction and kept, so it imports
none of training/byte_lm_door_run.mojo; in a split build they are the neural stack unit's, which already compiles the
GPU byte LM, and the meta unit compiles no session. A step is what it was: one indirect call through the record.

DEVICES IN PARALLEL, STATE PLACED ONCE. The replica / model-pool / offload sessions place every device's replica, layer
owners and optimizer ranges once at OPEN and keep them for the trainer's life (the door's sessions, unchanged); each
step runs the devices as the session schedules them. Nothing here re-places state per step.

QUERIES (admit methods, grammar C59: op PREDICT, `call.flags` = MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN,
`call.block` the query, `call.values` the finals, the array block and the dst block the caller's words; every output
a RESULT field appended to `call.result_sink`, or written into the caller's dst where the method declares it):
  trainer  (lane w540-p4: the queries of LanguageModelTrainer(devices=) that only the devices serve; 40 train_step,
           42 state_dict(rank), 43 export_raw(rank), 45 export_gradients(rank) and 54 checkpoint are gone with the
           class: the base trainer's train_step / state_dict / export_gradients / save serve them, and
           train_step_from (41) gathers its shards here, `cross_trainer_gather`, then steps as train_step)
           44 set_lr(lr)                         lr
           46 shard_gradient(ids)                loss, gradient
           47 apply_gradient(total)              completed_steps
           48 fold_reset(prefix)                 (none)
           49 shard_gradient_fold(ids)           loss
           50 fold_add(gradient)                 (none)
           51 fold_export()                      total (dst: in place)
           52 optimizer_ownership()              ownership (rows x fields, int64), fields (TEXT)
           53 model_ownership()                  the same
           55 close()                            (none)
  worker   60 run()                              committed
           61 drain_events()                     the events since the last drain (module note of the schema)
EXPORT (MEMBER_BLOCK_SCALARS): worker [committed, shard count, chained, retain_gradients] (lane w540-p4: the retired
class's trainer SCALARS and has_device_fold are gone; LanguageModelTrainer(devices=) reads its own). rt4r2-rest
(2026-12-08): the fitted digest's private blocks _parameters, _m, _v, _flags, _lr of a Worker's trainer are
`cross_trainer_weights`: state_dict's gather, once per committed step, never opening a session.

CARE (one row per entry in p1c2-RESULT.md): construction copies the state once (the door copies it into its admitted
Arrays once); a step is the cell's pointer, the shard addresses refilled IN PLACE in a kept list (the door built a new
List per step), the losses in a kept list, one session call, and the RESULT copy every RESULT pays; the ids and the
gradients are read in place from the caller's words (the door borrowed them in place when contiguous). An export
writes straight into the caller's dsts when given (`into`), else into kept buffers. A worker's run allocates its frame
buffers once per run (the door's `cross_worker_begin`) and its witness buffers once per run; per step it appends the
event row once (the door built a dict per step) and one log line only with log_path (the door: the same).

SECOND BINARY: compiled into the C library only (through core/cross_vendor_member.mojo). State: the cells here are heap
objects owned by the member store's slots (`MojolearnCrossVendorMemberStoreV1`, a process slot of each library);
the schedule session and its descriptor record belong to the cell that made them and are freed with it; the device
work table and the byte-LM device caches they reach are the column's named process slots, shared by name with a
Python image of the same column (same source, same layout). A C trainer's session never crosses to Python.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy, bitcast
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.device_plan import device_plan_logical
from std.math import isfinite
from std.ffi import c_int, c_uint, external_call
from std.sys.info import CompilationTarget
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_I32, MEMBER_F32,
)
# lane w776: a Worker handed whole to a save and taken back from it
from core.member_walk import (
    walk_row_f32, walk_row_f64, walk_take_f32, walk_take_f64, walk_take_i32, walk_take_i64,
)
from core.saved_parts import (
    saved_row_i64, saved_row_u8, saved_take_u8, saved_texts, saved_take_texts, saved_damaged, saved_texts_count,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_COLUMN_MAJOR (core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR; not
#: imported from there: the door imports the route resolver, whose rows import this member, a module cycle)
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR, SCHEMA_DTYPE_TEXT
from core.member_schema_text import schema_float_repr
from core.member_result import member_result_array
from core.member_state_entry import member_state_at
from core.result_store import ResultArray
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.parallel_entry_table import PB_OPERATION_COUNT
from parallel.parallel_base_entry_host import parallel_base_host_v1
from parallel.parallel_base_entry_device import parallel_base_device_v1
from core.device_work_lock import device_work_at, DeviceWorkHold
from core.neural_descriptor_run import NeuralDescriptorRecord
from core.native_json_value import (
    JsonDoc, json_parse, json_member, json_kind, json_count, json_item, json_string, json_number_int,
    json_escape_into, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, JSON_NULL,
)
from core.native_transport_run import transport_clock, transport_hostname
from core.native_posix_transport_run import posix_close, posix_errno, posix_failure
from training.byte_checkpoint_native_run import ByteCheckpointWriteFailure, byte_file_read
from tokenizer.lm_corpus_files_run import corpus_run_file_size
from tokenizer.lm_batch_run import lm_batch_dims, lm_batch_steps_run
from parallel.parallel_byte_native_run import (
    ParallelByteSession, PARALLEL_SCHEDULE_ABI_NAME, PARALLEL_SCHEDULE_OPERATIONS,
    PARALLEL_REPLICA, PARALLEL_MODEL_POOL, PARALLEL_OFFLOAD, PARALLEL_SCALAR_LR,
    parallel_session_apply_gradient, parallel_session_close, parallel_session_export, parallel_session_fold,
    parallel_session_fold_export, parallel_session_open, parallel_session_openable, parallel_session_ownership,
    parallel_session_ownership_capacity, parallel_session_ownership_width, parallel_session_require_split,
    parallel_session_rollback, parallel_session_schedule_name, parallel_session_set_lr,
    parallel_session_shard_gradient, parallel_session_step_begin, parallel_session_step_commit,
    byte_optimizer_scalar_admit, byte_devices_admit, byte_pool_optimizer, byte_model_pool_admit,
)
from training.cross_vendor_native_run import (
    CROSS_SCHEME_V1, CROSS_SCHEME_SLICED, CROSS_CONTINUE, CROSS_COMMIT, CROSS_DONE, CROSS_HOST_FOLD,
    CrossFeed, CrossRates, CrossWorkerState, cross_scheme_name, cross_worker_begin, cross_worker_end,
    cross_worker_receive, cross_worker_hello, cross_worker_reply, cross_worker_command, cross_worker_host_fold_with,
    _cross_nap,
)
from training.cross_vendor_socket_run import cross_socket_open
from training.parallel_byte_impl import (
    parallel_require_finite_f32, parallel_require_nonnegative_f32, parallel_require_binary_i32,
)
from training.byte_lm_trainer_core import ByteCoreData
from training.byte_lm_checkpoint_codec import (
    ByteShape, byte_shape_of_words, byte_state_text, byte_shape_of_data, byte_shape_of_doc, byte_state_fields_check, byte_state_from_doc,
    byte_json_checkpoint_write_path, byte_binary_checkpoint_write, byte_value_error, _decoded_array,
)
from training.training_state_validation import training_byte_shape_validate
# lane w57-trainer (2026-12-13): a LanguageModelTrainer state's typed copy through its seam (was `_trainer` of
# training/byte_lm_member.mojo, which made this module's unit compile the whole LmByte member)
from training.seam_byte_lm_state import byte_lm_state_copy_into
# lane w58-finish (2026-12-13): the leaf of the TokenBatches state (was tokenizer/tokenizer_member.mojo, which made the
# meta unit compile the tokenizer member and its GPU entries for a slot lookup and a request; train_step_from makes
# the same two direct calls per step as before)
from tokenizer.tokenizer_slot import tok_member_slot, TokSlotPtr, TOK_KIND_BATCHES, TOK_FAMILY, _request as _tok_request
# lane w57-trainer (2026-12-13): the cooperative sessions (training/byte_lm_door_run.mojo) are reached through their two
# entries only, asked ONCE per trainer construction (training/seam_byte_schedule.mojo: the direct names in the single
# library, the neural stack unit's in a split build), so this module and the meta unit compile none of them
from core.entry_table import entry_ref_call
from training.seam_byte_schedule import byte_schedule_entry, byte_schedule_cell_entry, byte_schedule_release_entry
from core.byte_lm_schedule_cell_words import (
    BYTE_SCHEDULE_CELL_NEW, BYTE_SCHEDULE_CELL_OPERATIONS, ByteScheduleRelease,
)

# ---- the kinds of this file (core/cross_vendor_member.mojo kinds 0-2 are the member's own)
comptime CROSS_KIND_WORKER = 3
# (kind 4, the retired multi-device byte LM trainer class: retired by lane w540-p4, NO_DUPLICATES P4; never reuse the number)

# ---- the training cell's queries (LanguageModelTrainer(devices=)'s devices-only methods; 40, 42, 43, 45 and 54
# retired with the class by lane w540-p4)
comptime PT_Q_TRAIN_STEP_FROM = 41
comptime PT_Q_SET_LR = 44
comptime PT_Q_SHARD_GRADIENT = 46
comptime PT_Q_APPLY_GRADIENT = 47
comptime PT_Q_FOLD_RESET = 48
comptime PT_Q_SHARD_GRADIENT_FOLD = 49
comptime PT_Q_FOLD_ADD = 50
comptime PT_Q_FOLD_EXPORT = 51
comptime PT_Q_OPTIMIZER_OWNERSHIP = 52
comptime PT_Q_MODEL_OWNERSHIP = 53
comptime PT_Q_CLOSE = 55
# ---- worker queries
comptime WK_Q_RUN = 60
comptime WK_Q_DRAIN = 61

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _ResultsPtr = MutPointer[List[ResultArray], MutUntrackedOrigin]


def _classed(error: Error) -> Error:
    """The door's error words: a text without a class word is a ValueError (bindings/py_error_raise.mojo
    `native_error_raise`); a classed one is kept."""
    var text = String(error)
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one class word)
        var b = Int(view[i])
        if b == 58:
            var word = String(text[byte=0:i])
            if word.endswith("Error") or word.endswith("Mismatch") or word.endswith("Exception"):
                return Error(text)
            break
        if b == 32:
            break
    return Error("ValueError: " + text)


def cross_fold_entry() -> EntryRef:
    """The base entry compiled into this library for its column: the gathered and the host chained fold's body (the
    entry a Python image publishes for the door; core/cross_vendor_member.mojo's Coordinator calls it too)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(parallel_base_host_v1, entry_ref_word(m, v, PB_OPERATION_COUNT))
    else:
        return EntryRef(parallel_base_device_v1, entry_ref_word(m, v, PB_OPERATION_COUNT))


# ---------------------------------------------------------------- the admit method's words


def _final(call: _CallPtr, at: Int) raises -> MutPointer[SchemaValue, MutUntrackedOrigin]:
    """Final `at` of an admit method (the reader's values in the method's params order, defaults included)."""
    if call[].values == 0 or call[].value_count <= at:
        raise Error("TypeError: mojolearn core C API: a keyword of this method is missing from its values")
    return MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=call[].values).unsafe_offset(at)


def _final_int(call: _CallPtr, at: Int, label: String, low: Int, high: Int) raises -> Int:
    """The door's `_parallel_int(value, low, high, label)` (the schema refused another kind in its words)."""
    var v = _final(call, at)
    var n = Int(v[].integer)
    if Float64(n) != v[].number:
        raise Error("ValueError: " + label + " must be an integer")
    if n < low or n > high:
        raise Error("ValueError: " + label + " outside admitted range")
    return n


def _f32_admit(value: Float64, label: String) raises -> Float32:
    """The door's `_parallel_float`: finite, within float32, rounded once."""
    if not isfinite(value) or abs(value) > Float64(3.4028234663852886e38):
        raise Error("ValueError: " + label + " must be finite float32")
    return Float32(value)


struct _Arr(ImplicitlyCopyable, Movable):
    """One array of the method's block (grammar C54): the caller's words, borrowed for the call."""
    var data: Int
    var rank: Int
    var dtype: Int
    var column_major: Bool
    var extents: Int

    def __init__(out self):
        self.data = 0
        self.rank = 0
        self.dtype = -1
        self.column_major = False
        self.extents = 0

    def extent(self, i: Int) -> Int:
        return Int(_I64P(unsafe_from_address=self.extents)[unsafe_offset=i]) if self.extents != 0 and i < self.rank else 0


def _array(call: _CallPtr, at: Int) -> _Arr:
    """Array `at` of the block, or an empty `_Arr` (data 0) when the caller gave none there (an optional array)."""
    var a = _Arr()
    if call[].arrays == 0 or at >= call[].array_count:
        return a
    a.data = _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=at]
    a.rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=at]) if call[].array_ranks != 0 else 0
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=at]) if call[].array_dtypes != 0 else -1
    a.dtype = word & 255
    a.column_major = (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0
    a.extents = _IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=at] if call[].array_shapes != 0 else 0
    return a


def _input(a: _Arr, dims: List[Int], integer: Bool) raises -> Int:
    """The door's `_parallel_borrow` admission of one input read in place: the exact dtype, the rank, every extent
    (`dims`), row-major. Its address."""
    if a.data == 0:
        raise Error("TypeError: parallel input requires exact float32 or int32 buffer dtype")
    if a.dtype != (MEMBER_I32 if integer else MEMBER_F32):
        raise Error("TypeError: parallel input requires exact float32 or int32 buffer dtype")
    if a.rank != len(dims):
        raise Error("ValueError: parallel input has wrong rank")
    for i in range(len(dims)):  # small-loop(the input's two or three extents)
        if a.extent(i) != dims[i]:
            raise Error("ValueError: parallel input has wrong shape")
    if a.column_major and len(dims) > 1:
        raise Error("TypeError: parallel input requires a row-major buffer")
    return a.data


def _dst(call: _CallPtr, k: Int, count: Int, integer: Bool) raises -> Int:
    """The caller's dst `k` (Python's `into=`) when given: the door's export-target checks (dtype, the exact
    contiguous one-dimensional shape); 0 when none is given there."""
    if call[].dsts == 0 or k >= call[].dst_count:
        return 0
    var address = _IntP(unsafe_from_address=call[].dsts)[unsafe_offset=k]
    if address == 0:
        return 0
    var dtype = Int(_I64P(unsafe_from_address=call[].dst_dtypes)[unsafe_offset=k]) & 255 if call[].dst_dtypes != 0 else -1
    if dtype != (MEMBER_I32 if integer else MEMBER_F32):
        raise Error("TypeError: export target has wrong dtype")
    var rank = Int(_I64P(unsafe_from_address=call[].dst_ranks)[unsafe_offset=k]) if call[].dst_ranks != 0 else -1
    var extents = _IntP(unsafe_from_address=call[].dst_shapes)[unsafe_offset=k] if call[].dst_shapes != 0 else 0
    if rank != 1 or extents == 0 or Int(_I64P(unsafe_from_address=extents)[unsafe_offset=0]) != count:
        raise Error("ValueError: export target must have the exact contiguous one-dimensional shape")
    return address


def _sink(call: _CallPtr) raises -> _ResultsPtr:
    if call[].result_sink == 0:
        raise Error("RuntimeError: mojolearn core: an admit method was called without its RESULT list")
    return _ResultsPtr(unsafe_from_address=call[].result_sink)


def _put(call: _CallPtr, name: String, view: MemberMatrix, rank: Int) raises:
    """One RESULT field (core/member_result.mojo: one copy, as every RESULT)."""
    _sink(call)[].append(member_result_array(name, view, rank))


def _put_i64(call: _CallPtr, name: String, value: Int) raises:
    var word = List[Int64](length=1, fill=Int64(value))
    _put(call, name, MemberMatrix(Int(word.unsafe_ptr()), 1, 1, MEMBER_I64), 0)
    _ = len(word)


def _put_f64(call: _CallPtr, name: String, value: Float64) raises:
    var word = List[Float64](length=1, fill=value)
    _put(call, name, MemberMatrix(Int(word.unsafe_ptr()), 1, 1, MEMBER_F64), 0)
    _ = len(word)


def _text_block(mut dst: List[UInt8], text: String):
    """One NUL-ended value of a TEXT block."""
    var view = text.as_bytes()
    for b in range(len(view)):  # small-loop(the bytes of one short value)
        dst.append(view[b])
    dst.append(UInt8(0))


def _put_text(call: _CallPtr, name: String, text: String) raises:
    var bytes = List[UInt8]()
    _text_block(bytes, text)
    _put(call, name, MemberMatrix(Int(bytes.unsafe_ptr()), 1, len(bytes), SCHEMA_DTYPE_TEXT), 1)
    _ = len(bytes)


def _put_texts(call: _CallPtr, name: String, bytes: List[UInt8]) raises:
    """A TEXT field of several NUL-ended values (0 x 0: none)."""
    var rows = 1 if len(bytes) > 0 else 0
    _put(call, name, MemberMatrix(Int(bytes.unsafe_ptr()), rows, len(bytes), SCHEMA_DTYPE_TEXT), 1)


def _put_bytes_text(call: _CallPtr, name: String, bytes: List[UInt8]) raises:
    """A JSON text output: one TEXT value (its bytes, then one NUL)."""
    var held = List[UInt8](capacity=len(bytes) + 1)
    for i in range(len(bytes)):  # cpu-route: one copy of a bounded metadata text, once per call
        held.append(bytes[i])
    held.append(UInt8(0))
    _put(call, name, MemberMatrix(Int(held.unsafe_ptr()), 1, len(held), SCHEMA_DTYPE_TEXT), 1)
    _ = len(held)


# ================================================================ the training cell of LanguageModelTrainer(devices=)


def _schedule_release_none(address: Int) abi("C") -> NoneType:
    """The release entry of a cell that owns no schedule session (the CPU column makes none, and a GPU cell holds
    this until `cross_trainer_new` asked the real one): nothing to destroy. `cross_trainer_free` calls the cell's
    release entry only when `schedule_session` is set, so this body is the field's typed empty value, never a path."""
    return None


struct CrossTrainerCell(Movable):
    """One trainer (the door's `ParallelByteOwner` without its Python pins): the typed session, the admitted state's
    metadata and (until the session opens) its four arrays, the schedule session and its descriptor record (GPU
    column), and the buffers every call reuses."""
    var session: ParallelByteSession
    var meta: ByteCoreData
    var shape: ByteShape
    var record: Int
    var schedule_session: Int
    # OWNERSHIP of `schedule_session` (lane w58-finish; the contract: core/byte_lm_schedule_cell_words.mojo): this
    # cell is the session's one owner. `cross_trainer_new` asks NEW for it and writes the address here once; every
    # `parallel_session_*` call borrows it for that call; `cross_trainer_free` releases it exactly once through
    # `schedule_release` (training/byte_lm_door_run.mojo `byte_lm_schedule_session_release_v1`, which cannot raise),
    # kept from construction, then destroys this cell. `_schedule_release_none` on the CPU column, which makes none.
    var schedule_release: ByteScheduleRelease
    var losses: List[Float64]
    var shard_addresses: List[Int]
    var staging: List[Int32]
    var steps: List[Int]
    var export_p: List[Float32]
    var export_m: List[Float32]
    var export_v: List[Float32]
    var export_flags: List[Int32]
    var gradient: List[Float32]
    var ownership: List[Int]
    var loss: List[Float64]
    # rt4r2-rest (2026-12-08): the digest's gather (`cross_trainer_weights`): the committed step whose rank-0 export the
    # kept export_* buffers hold (-1 none: any other export into them, `_export_into`, clears it), and the rate word
    var digest_step: Int
    var digest_lr: List[Float64]

    def __init__(out self, var session: ParallelByteSession, var meta: ByteCoreData, var shape: ByteShape):
        self.session = session^
        self.meta = meta^
        self.shape = shape^
        self.record = 0
        self.schedule_session = 0
        self.schedule_release = _schedule_release_none
        self.losses = List[Float64]()
        self.shard_addresses = List[Int]()
        self.staging = List[Int32]()
        self.steps = List[Int]()
        self.export_p = List[Float32]()
        self.export_m = List[Float32]()
        self.export_v = List[Float32]()
        self.export_flags = List[Int32]()
        self.gradient = List[Float32]()
        self.ownership = List[Int]()
        self.loss = List[Float64](length=1, fill=0.0)
        self.digest_step = -1
        self.digest_lr = List[Float64](length=1, fill=0.0)


comptime CrossTrainerPtr = MutPointer[CrossTrainerCell, MutUntrackedOrigin]


def cross_trainer(address: Int) raises -> CrossTrainerPtr:
    if address == 0:
        raise Error("RuntimeError: mojolearn core: this LanguageModelTrainer holds no devices training cell")
    return CrossTrainerPtr(unsafe_from_address=address)


def cross_lm_state_copy(state_word: Int) raises -> ByteCoreData:
    """`LanguageModelTrainer.state_dict()` of a family-71 trainer state of this library (lane LM2's cell), as a
    detached typed state: an open resident session downloads its state once (the device keeps it, as the door's
    export), a closed trainer's host arrays are copied once each. Lane w57-trainer (2026-12-13): the copy is the LmByte
    member's own (training/byte_lm_member.mojo `byte_lm_trainer_state_copy`, this function's former body word for
    word), asked through training/seam_byte_lm_state.mojo: the direct call in the single library, one call of the
    lmbyte unit in a split build. Once per trainer or Worker built from a trainer state; the empty value below is
    replaced whole by the answer (its lists hold nothing: one 8-word scalars list is made and dropped)."""
    var data = ByteCoreData(List[Int](), 0, 0, False, String(""), 0, False)
    byte_lm_state_copy_into(state_word, Int(Pointer(to=data)))
    _ = data.n_total  # assigned through its address by the copy
    return data^


def _validate_state(mut data: ByteCoreData) raises:
    """The door's `_parallel_validate_state` checks a typed state still needs (bindings/parallel_byte_native_door.mojo
    :643-730; the registry, profile and mode were admitted by the state's own construction on this library): AdamW
    without Nesterov, the eight optimizer scalars as float32 in the door's order and ranges, the step range, then the
    arrays' finite / nonnegative / binary scans."""
    if data.kind != 2 or data.nesterov != 0:
        raise Error("ValueError: Byte-LM first profile requires AdamW without Nesterov")
    var names = [String("lr"), String("beta1"), String("beta2"), String("eps"), String("weight_decay"),
                 String("momentum"), String("dampening"), String("max_norm")]
    for i in range(8):  # small-loop(the eight optimizer scalars, once per construction)
        var number = _f32_admit(data.scalars[i], names[i])
        try:
            byte_optimizer_scalar_admit(names[i], number)
        except error:
            raise _classed(error)
        data.scalars[i] = Float64(number)
    if data.completed < 0 or data.completed > 999999:
        raise Error("ValueError: completed_steps outside admitted range")
    try:
        parallel_require_finite_f32(Int(data.parameters.unsafe_ptr()), data.n_total)
        parallel_require_finite_f32(Int(data.m.unsafe_ptr()), data.n_total)
        parallel_require_finite_f32(Int(data.v.unsafe_ptr()), data.n_total)
        parallel_require_nonnegative_f32(Int(data.v.unsafe_ptr()), data.n_total)
        parallel_require_binary_i32(Int(data.flags.unsafe_ptr()), data.n_tensors)
    except error:
        raise _classed(error)


def cross_trainer_new(var data: ByteCoreData, devices: List[Int], logical_shards: Int, pool_given: Bool,
                      pool_value: Bool, schedule: Int) raises -> Int:
    """The door's `parallel_byte_init` (:732-791) after its kind checks (the schema's): the shard count, the device
    count and indices, the pooled-optimizer rule, the state, the model-pool rule, in the door's order and words; the
    session (lazy: no device work) and, on a GPU library, its schedule session and descriptor record. A new cell."""
    if logical_shards < 1 or logical_shards > 1024:
        raise Error("ValueError: logical_shards outside admitted range")
    try:
        byte_devices_admit(schedule, len(devices), logical_shards)
    except error:
        raise _classed(error)
    var ids = List[Int](capacity=len(devices))
    # (lane w507) a repeat is admitted on the thread of the verify's multi-driver check (core/device_plan.mojo THE
    # MULTI-DRIVER CHECK'S LOGICAL RANKS)
    var logical = len(devices) > 1 and device_plan_logical() > 0
    for i in range(len(devices)):  # small-loop(the trainer's device indices, once per construction)
        var id = devices[i]
        if id < 0 or id > 2147483647:
            raise Error("ValueError: device index outside admitted range")
        for j in range(0 if logical else len(ids)):  # small-loop(the indices admitted so far)
            if ids[j] == id:
                raise Error("ValueError: devices must be distinct nonnegative integer indices")
        ids.append(id)
    var pooled = False
    try:
        pooled = byte_pool_optimizer(schedule, pool_given, pool_value)
    except error:
        raise _classed(error)
    _validate_state(data)
    var shape = byte_shape_of_data(data)
    try:
        byte_model_pool_admit(schedule, len(ids), shape.layers() if schedule == PARALLEL_MODEL_POOL else 0)
    except error:
        raise _classed(error)
    var dims = List[Int](capacity=10)
    for i in range(9):  # small-loop(the nine shape dimensions)
        dims.append(shape.d[i])
    if shape.chunked:
        dims.append(1)
    var scalars = data.scalars.copy()
    var session = ParallelByteSession(0, schedule, pooled, ids^, logical_shards, dims^, data.n_total, data.n_tensors,
                                      data.completed, 2, False, scalars^)
    var cell = CrossTrainerCell(session^, data^, shape^)
    cell.losses = List[Float64](length=logical_shards, fill=0.0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # the schedule's descriptor record (the door's connected provider, here compiled in) and the lazy schedule
        # session; the device's work lock is resolved ONCE here and held by each session call.
        # lane w57-trainer: the schedule table, the session's cell entry and (lane w58-finish) its release entry are
        # asked ONCE here (training/seam_byte_schedule.mojo): the table is kept in the record, exactly where
        # `byte_lm_schedule_v1` was written before (every later OPEN / STEP / EXPORT / CLOSE is the same one indirect
        # call through the record), the cell entry is called once for NEW, the release entry is kept in the cell for
        # its one free. Everything that can refuse (the three asks, the work lock, NEW last) runs before the session
        # exists and before the record's allocation, so a refusal leaves nothing behind; nothing after NEW can raise.
        var schedule_entry = byte_schedule_entry()
        var schedule_cell = EntryRef(byte_schedule_cell_entry(), entry_ref_word(
            MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, BYTE_SCHEDULE_CELL_OPERATIONS))
        cell.schedule_release = byte_schedule_release_entry()
        var work = device_work_at(MEMBER_ROUTE_VENDOR)
        var kind: Array[Int, 1] = [schedule]
        var held = entry_ref_call(schedule_cell, BYTE_SCHEDULE_CELL_NEW, 0, 0, Int(kind.unsafe_ptr()), 1, 0, 0)
        _ = kind
        var record = unsafe_alloc[NeuralDescriptorRecord](1)
        record.unsafe_write(NeuralDescriptorRecord(String(PARALLEL_SCHEDULE_ABI_NAME), schedule_entry,
                                                   PARALLEL_SCHEDULE_OPERATIONS))
        record[].work = work
        cell.record = Int(record)
        cell.schedule_session = held
        cell.session.provider = Int(record)
    var p = unsafe_alloc[CrossTrainerCell](1)
    p.unsafe_write(cell^)
    return Int(p)


def cross_trainer_free(address: Int):
    """FREE: the session closed quietly (the door's record finalizer), the schedule session and record released."""
    if address == 0:
        return
    var c = CrossTrainerPtr(unsafe_from_address=address)
    _ = parallel_session_close(c[].session)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # THE DEVICE-WORK LOCK (lane concurrency): the schedule session's deinit frees device buffers and contexts
        # (all of them when the quiet close above was refused as busy); this family's member calls carry no work
        # address (core/member_route_resolve.mojo: the coordinator waits on the network), so the free holds the
        # record's own address here, after the close and never across it
        var work = 0
        if c[].record != 0:
            work = MutPointer[NeuralDescriptorRecord, MutUntrackedOrigin](unsafe_from_address=c[].record)[].work
        var hold = DeviceWorkHold(work)
        if c[].schedule_session != 0:
            # the session is destroyed and freed by the library that made it, through the release entry kept at
            # construction (training/byte_lm_door_run.mojo `byte_lm_schedule_session_release_v1`: the
            # `unsafe_deinit_pointee` + `free` this function made itself before lane w57-trainer, still under the
            # hold above). The entry cannot raise and answers no status (lane w58-finish: it replaced a descriptor
            # FREE whose refusal was swallowed here), so nothing is caught or dropped. This cell is the session's
            # one owner and this is its one release: the cell is destroyed below and the address dies with it.
            var release = c[].schedule_release
            release(c[].schedule_session)
        hold.give()
        if c[].record != 0:
            var record = MutPointer[NeuralDescriptorRecord, MutUntrackedOrigin](unsafe_from_address=c[].record)
            record.unsafe_deinit_pointee()
            record.unsafe_free()
    c.unsafe_deinit_pointee()
    c.unsafe_free()


def cross_trainer_open(c: CrossTrainerPtr) raises:
    """The door's `parallel_byte_open` (:799-835): open once; the host arrays then leave the retained state."""
    if not parallel_session_openable(c[].session):
        return
    if c[].session.provider == 0 or c[].schedule_session == 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # the declared by-design sentence (bindings/mojolearn/_parallel_pool.py `_cpu_refusal`)
            raise Error("NotImplementedError: no CPU implementation of the cooperative multi-GPU driver byte_lm_"
                        + parallel_session_schedule_name(c[].session) + " yet: its sessions live inside the GPU "
                        + "byte-LM binding, which no host binding restates")
        else:
            raise Error("NotImplementedError: installed binding has no cooperative GPU byte-LM session")
    var addresses: List[Int] = [Int(c[].meta.parameters.unsafe_ptr()), Int(c[].meta.m.unsafe_ptr()),
                                Int(c[].meta.v.unsafe_ptr()), Int(c[].meta.flags.unsafe_ptr())]
    parallel_session_open(c[].session, c[].schedule_session, addresses)
    c[].meta.parameters = List[Float32]()
    c[].meta.m = List[Float32]()
    c[].meta.v = List[Float32]()


def _publish(c: CrossTrainerPtr):
    """The door's `_parallel_publish`: the retained metadata follows the committed step and the rate in effect."""
    c[].meta.completed = c[].session.completed
    c[].session.mirror_completed = c[].session.completed
    if c[].session.lr_stale:
        c[].meta.scalars[PARALLEL_SCALAR_LR] = c[].session.scalars[PARALLEL_SCALAR_LR]
        c[].session.lr_stale = False


# (lane w540-p4: `_export_into`, the old class's state_dict / export_raw / export_gradients(rank, into=) targets, is
# gone with them: the base trainer's exports write into its own blocks, `cross_trainer_state_into` /
# `cross_trainer_gradients_into`)


def cross_trainer_weights(address: Int, which: Int) raises -> MemberMatrix:
    """The trainer's state as the fitted digest reads it (rt4r2-rest, 2026-12-08; core/member_digest.mojo): `which` 0
    parameters, 1 m, 2 v (float32[n_total]), 3 flags (int32[n_tensors]), 4 lr (the float32 rate as float64, the
    rate the next step reads). The SAME gather state_dict(0) does (`cross_trainer_state_into`: one `parallel_session_export` of
    rank 0 into the cell's kept buffers), made once per committed step and reused by the other words of one digest
    read (`digest_step`); never on a step. A trainer whose session is not open yet answers its host arrays (the state
    the open would upload: no export, no session opened here, ever); a closed or lost trainer has no state and
    answers AttributeError (the digest skips it). A view valid until the trainer's next call or free."""
    var c = cross_trainer(address)
    var n = c[].session.n_total
    var nt = c[].session.n_tensors
    if c[].session.closed or c[].session.lost:
        raise Error("AttributeError: this LanguageModelTrainer's devices session is closed or lost: it holds no state")
    if which == 4:
        c[].digest_lr[0] = Float64(Float32(c[].session.scalars[PARALLEL_SCALAR_LR]))
        return MemberMatrix(Int(c[].digest_lr.unsafe_ptr()), 1, 1, MEMBER_F64)
    if c[].session.handle == 0:
        # not open: the admitted host arrays are the state (cross_trainer_open uploads exactly these)
        if (len(c[].meta.parameters) != n or len(c[].meta.m) != n or len(c[].meta.v) != n
                or len(c[].meta.flags) != nt):
            raise Error("AttributeError: this LanguageModelTrainer's devices session holds no host state to read")
        if which == 3:
            return MemberMatrix(Int(c[].meta.flags.unsafe_ptr()), 1, nt, MEMBER_I32)
        if which == 0:
            return MemberMatrix(Int(c[].meta.parameters.unsafe_ptr()), 1, n, MEMBER_F32)
        if which == 1:
            return MemberMatrix(Int(c[].meta.m.unsafe_ptr()), 1, n, MEMBER_F32)
        return MemberMatrix(Int(c[].meta.v.unsafe_ptr()), 1, n, MEMBER_F32)
    if c[].digest_step != c[].session.completed:
        if len(c[].export_p) != n:
            c[].export_p = List[Float32](length=n, fill=0.0)
        if len(c[].export_m) != n:
            c[].export_m = List[Float32](length=n, fill=0.0)
        if len(c[].export_v) != n:
            c[].export_v = List[Float32](length=n, fill=0.0)
        if len(c[].export_flags) != nt:
            c[].export_flags = List[Int32](length=nt, fill=0)
        var targets: List[Int] = [Int(c[].export_p.unsafe_ptr()), Int(c[].export_m.unsafe_ptr()),
                                  Int(c[].export_v.unsafe_ptr()), Int(c[].export_flags.unsafe_ptr())]
        c[].digest_step = -1
        parallel_session_export(c[].session, 0, False, targets)
        c[].digest_step = c[].session.completed
    if which == 0:
        return MemberMatrix(Int(c[].export_p.unsafe_ptr()), 1, n, MEMBER_F32)
    if which == 1:
        return MemberMatrix(Int(c[].export_m.unsafe_ptr()), 1, n, MEMBER_F32)
    if which == 2:
        return MemberMatrix(Int(c[].export_v.unsafe_ptr()), 1, n, MEMBER_F32)
    return MemberMatrix(Int(c[].export_flags.unsafe_ptr()), 1, nt, MEMBER_I32)


def _ownership(c: CrossTrainerPtr, call: _CallPtr, model: Bool) raises:
    """The door's `_parallel_ownership` (:980-1021): one row per owner, the device word first (the caller's device
    index, as the door's `device` key), then the record's words; `fields` names the columns."""
    if model and c[].session.schedule != PARALLEL_MODEL_POOL:
        raise Error("ValueError: model_ownership requires schedule='model_pool'")
    if c[].session.schedule == PARALLEL_OFFLOAD:
        raise Error("NotImplementedError: offloaded state lives on the host; no resident GPU optimizer owners")
    cross_trainer_open(c)
    var width = parallel_session_ownership_width(c[].session)
    var capacity = parallel_session_ownership_capacity(c[].session)
    if len(c[].ownership) != capacity:
        c[].ownership = List[Int](length=capacity, fill=0)
    var rows = parallel_session_ownership(c[].session, c[].ownership)
    var devices = len(c[].session.devices)
    var fields = List[UInt8]()
    var table = List[Int64]()
    if c[].session.schedule == PARALLEL_MODEL_POOL:
        for name in [String("device"), String("first"), String("count"), String("parameter_bytes"),  # small-loop(field names)
                     String("moment_bytes"), String("rollback_bytes"), String("gradient_bytes")]:
            _text_block(fields, name)
        for i in range(rows):  # driver-loop: over the model chunks each device owns
            var owner = c[].ownership[i * width]
            if owner < 0 or owner >= devices:
                raise Error("RuntimeError: native ownership names an unknown device owner")
            table.append(Int64(c[].session.devices[owner]))
            for j in range(6):  # small-loop(six ownership record words)
                table.append(Int64(c[].ownership[i * width + j + 1]))
        _put(call, "ownership", MemberMatrix(Int(table.unsafe_ptr()), rows, 7, MEMBER_I64), 2)
    else:
        for name in [String("device"), String("first"), String("count"), String("moment_bytes"),  # small-loop(field names)
                     String("rollback_bytes"), String("reduction_bytes")]:
            _text_block(fields, name)
        if rows != devices:
            raise Error("RuntimeError: native ownership row count differs from devices")
        for i in range(rows):  # driver-loop: over actual physical device ownership records
            table.append(Int64(c[].session.devices[i]))
            for j in range(5):  # small-loop(five ownership record words)
                table.append(Int64(c[].ownership[i * width + j]))
        _put(call, "ownership", MemberMatrix(Int(table.unsafe_ptr()), rows, 6, MEMBER_I64), 2)
    _put_texts(call, "fields", fields)
    _ = len(table)
    _ = len(fields)


def cross_trainer_gather(address: Int, call: _CallPtr) raises -> Int:
    """train_step_from(batches, steps)'s gather (bindings/lm_corpus_public_native_door.mojo `_batch_parallel_step`
    :355-383): each shard is `batches.ids(steps[k])`, gathered once into the kept staging buffer (no per-shard copy),
    in shard order: the rows (logical_shards * batch, length + 1) `cross_trainer_step_into` steps on. `batches` is a
    TokenBatches state of this library (lane LM1's family 70). The staging buffer's address (the cell keeps it until
    its next gather). Lane w540-p4: the step is the base trainer's (training/byte_lm_member.mojo), one loss."""
    var c = cross_trainer(address)
    var b = _final(call, 0)
    if b[].kind != SCHEMA_VALUE_ESTIMATOR or len(b[].handles) < 1:
        raise Error("TypeError: train_step_from: batches must be a TokenBatches")
    var entry = member_state_at(TOK_FAMILY, Int(b[].handles[0]))
    var slot = TokSlotPtr(unsafe_from_address=tok_member_slot(entry[].state))
    if slot[].kind != TOK_KIND_BATCHES:
        raise Error("TypeError: train_step_from: batches must be a TokenBatches")
    var s = _final(call, 1)
    var count = c[].session.logical_shards
    var batch = c[].session.dims[0]
    var length = c[].session.dims[1]
    var n_steps = len(s[].exact) if len(s[].exact) > 0 else len(s[].numbers)
    if n_steps != count:
        raise Error("ValueError: logical shard count mismatch")
    c[].steps.clear()
    for k in range(count):  # small-loop(the step's logical shards: one index each)
        var value = s[].numbers[k] if len(s[].numbers) > k else Float64(s[].exact[k])
        var step = Int(value)
        if Float64(step) != value or step < 0:
            raise Error("ValueError: mojolearn: step_index must be a nonnegative int")
        c[].steps.append(step)
    var request = _tok_request(slot)
    lm_batch_dims(request)
    if request.batch != batch or request.length != length:
        raise Error("ValueError: parallel input has wrong shape")
    var cells = batch * (length + 1)
    if len(c[].staging) != count * cells:
        c[].staging = List[Int32](length=count * cells, fill=0)
    var base = Int(c[].staging.unsafe_ptr())
    lm_batch_steps_run(request, c[].steps, base)
    return base


# (lane w540-p4: `cross_trainer_checkpoint_text` and `cross_trainer_from_checkpoint`, the old class's checkpoint()
# envelope {schema 'mojolearn.parallel-byte-lm.v1', logical_shards, reduction, state} and its restore, are gone with
# it: LanguageModelTrainer(devices=)'s save (lane w685: was export_checkpoint) writes the base trainer's JSON checkpoint
# of the one model and LanguageModelTrainer.load(path, devices=..., logical_shards=...) restores it onto the devices)


def cross_trainer_query(address: Int, call: _CallPtr, query: Int) raises:
    """A devices-only method of LanguageModelTrainer(devices=) (module note): the door's `parallel_byte_call`
    operation of the same name. (train_step_from's gather is `cross_trainer_gather`; its step is the base trainer's.)"""
    var c = cross_trainer(address)
    var n = c[].session.n_total
    if query == PT_Q_SET_LR:
        var lr = _f32_admit(_final(call, 0)[].number, "lr")
        parallel_session_set_lr(c[].session, lr)
        _publish(c)
        _put_f64(call, "lr", Float64(lr))
    elif query == PT_Q_SHARD_GRADIENT or query == PT_Q_SHARD_GRADIENT_FOLD:
        var fold = query == PT_Q_SHARD_GRADIENT_FOLD
        var dims: List[Int] = [c[].session.dims[0], c[].session.dims[1] + 1]
        var ids = _input(_array(call, 0), dims, True)
        cross_trainer_open(c)
        parallel_session_require_split(c[].session, "shard_gradient_fold" if fold else "shard_gradient")
        var target = 0
        var kept = False  # (audit-par) the dst admitted once (was a second `_dst` check after the step)
        if not fold:
            target = _dst(call, 1, n, False)
            if target == 0:
                if len(c[].gradient) != n:
                    c[].gradient = List[Float32](length=n, fill=0.0)
                target = Int(c[].gradient.unsafe_ptr())
                kept = True
        var loss = parallel_session_shard_gradient(c[].session, ids, target, fold)
        _put_f64(call, "loss", loss)
        if kept:
            _put(call, "gradient", MemberMatrix(target, 1, n, MEMBER_F32), 1)
    elif query == PT_Q_APPLY_GRADIENT:
        var dims: List[Int] = [n]
        var total = _input(_array(call, 0), dims, False)
        cross_trainer_open(c)
        parallel_session_require_split(c[].session, "apply_gradient")
        _put_i64(call, "completed_steps", parallel_session_apply_gradient(c[].session, total))
    elif query == PT_Q_FOLD_RESET or query == PT_Q_FOLD_ADD:
        var add = query == PT_Q_FOLD_ADD
        var a = _array(call, 0)
        var address = 0
        if a.data != 0:
            var dims: List[Int] = [n]
            address = _input(a, dims, False)
        elif add:
            raise Error("ValueError: fold_add requires a gradient")
        cross_trainer_open(c)
        parallel_session_require_split(c[].session, "fold_add" if add else "fold_reset")
        parallel_session_fold(c[].session, add, address)
    elif query == PT_Q_FOLD_EXPORT:
        var target = _dst(call, 0, n, False)
        var given = target != 0
        if not given:
            if len(c[].gradient) != n:
                c[].gradient = List[Float32](length=n, fill=0.0)
            target = Int(c[].gradient.unsafe_ptr())
        cross_trainer_open(c)
        parallel_session_require_split(c[].session, "fold_export")
        parallel_session_fold_export(c[].session, target)
        if not given:
            _put(call, "total", MemberMatrix(target, 1, n, MEMBER_F32), 1)
    elif query == PT_Q_OPTIMIZER_OWNERSHIP:
        _ownership(c, call, False)
    elif query == PT_Q_MODEL_OWNERSHIP:
        _ownership(c, call, True)
    elif query == PT_Q_CLOSE:
        var was_open = c[].session.handle != 0
        var failure = parallel_session_close(c[].session)
        if was_open and failure.byte_length() > 0:
            raise _classed(Error(failure))
    else:
        raise Error("NotImplementedError: LanguageModelTrainer(devices=) has no method " + String(query))


# ---- the LanguageModelTrainer(devices=) forms (lane w540-p4, NO_DUPLICATES P4: the class
# the retired multi-device byte LM trainer class became the base trainer's `devices`; training/byte_parallel_entry.mojo calls these for
# the LmByte member through training/seam_byte_parallel.mojo). Each writes into the caller's buffers and makes no
# RESULT field: the LmByte member answers through its own export blocks.


def cross_trainer_step_into(address: Int, ids: Int, losses: Int) raises -> Int:
    """ONE COMMITTED STEP of the base trainer's train_step(ids) with devices: `ids` the int32 rows (logical_shards *
    batch, length + 1), row-major, read in place; shard k is rows [k * batch, (k + 1) * batch) (contiguous, equal
    sizes: the session's shape fixes each shard's batch). The session opened, the step, the commit (a refused step
    rolls back). Each shard's loss is written into the caller's float64 words at `losses` (logical_shards of them), in
    shard order. Returns the committed step count."""
    var c = cross_trainer(address)
    var count = c[].session.logical_shards
    var cells = c[].session.dims[0] * (c[].session.dims[1] + 1)
    c[].shard_addresses.clear()
    for k in range(count):  # small-loop(one shard address per logical shard, refilled in place)
        c[].shard_addresses.append(ids + k * cells * 4)
    cross_trainer_open(c)
    var before = parallel_session_step_begin(c[].session, c[].shard_addresses, c[].losses)
    try:
        for k in range(count):  # small-loop(the step's logical shards: one loss each)
            _F64P(unsafe_from_address=losses)[unsafe_offset=k] = c[].losses[k]
    except error:
        parallel_session_rollback(c[].session, before)
        raise error^
    parallel_session_step_commit(c[].session, before)
    _publish(c)
    return before + 1


def cross_trainer_state_into(address: Int, p: Int, m: Int, v: Int, flags: Int) raises -> List[UInt8]:
    """The base trainer's state_dict() with devices: THE ONE MODEL's state (rank 0: every replica holds the same model
    after a committed step; the per-replica form `rank=` of the old class is gone) exported into the caller's buffers
    (float32[n_total] three times, int32[n_tensors]), the door's finite / nonnegative / binary checks, and the
    metadata as canonical JSON text (answered)."""
    var c = cross_trainer(address)
    var n = c[].session.n_total
    cross_trainer_open(c)
    c[].digest_step = -1
    var targets: List[Int] = [p, m, v, flags]
    parallel_session_export(c[].session, 0, False, targets)
    _publish(c)
    try:
        parallel_require_finite_f32(p, n)
        parallel_require_finite_f32(m, n)
        parallel_require_finite_f32(v, n)
        parallel_require_nonnegative_f32(v, n)
        parallel_require_binary_i32(flags, c[].session.n_tensors)
    except error:
        raise _classed(error)
    return byte_state_text(c[].meta, c[].shape, False, 0, 0, 0, 0)


def cross_trainer_gradients_into(address: Int, dst: Int) raises:
    """The base trainer's export_gradients() with devices: THE REDUCED GRADIENT the last committed step applied (the
    ordered sum of the logical shards' gradients, rank 0; the per-device form `rank=` of the old class is gone) into
    the caller's float32[n_total] words."""
    var c = cross_trainer(address)
    cross_trainer_open(c)
    c[].digest_step = -1
    var targets: List[Int] = [dst]
    parallel_session_export(c[].session, 0, True, targets)


def cross_trainer_info(address: Int, which: Int) raises -> Int:
    """One word of the trainer: 0 logical_shards, 1 the batch of one shard, 2 the committed step, 3 n_total, 4 the
    schedule, 5 whether the session is closed or lost (1)."""
    var c = cross_trainer(address)
    if which == 0:
        return c[].session.logical_shards
    if which == 1:
        return c[].session.dims[0]
    if which == 2:
        return c[].session.completed
    if which == 3:
        return c[].session.n_total
    if which == 4:
        return c[].session.schedule
    return 1 if (c[].session.closed or c[].session.lost) else 0


# (lane w540-p4: `cross_trainer_scalars`, the old class's SCALARS block (step_, logical_shards, pool_optimizer as
# resolved, schedule, n_total, n_tensors, has_device_fold), is gone with it: LanguageModelTrainer's step_ reads the
# cell's committed step (`cross_trainer_info`); logical_shards, pool_optimizer, schedule and devices are its params;
# has_device_fold is dropped (docs/TOMBSTONES.md))


# ================================================================ Worker (kind 3)


struct WorkerEvents(Movable):
    """The committed events since the last drain as parallel arrays (Python's list of event dicts; a None value is an
    empty TEXT value, a missing number NaN)."""
    var step: List[Int64]
    var state: List[UInt8]
    var total_sha256: List[UInt8]
    var losses: List[Float64]
    var shards: Int
    var hash_scheme: List[UInt8]
    var state_sha256: List[UInt8]
    var gradient_sha256: List[UInt8]
    var lr_f32_hex: List[UInt8]
    var losses_f32_hex: List[UInt8]
    var hash_seconds: List[Float64]
    var seconds: List[Float64]
    var checkpoint_path: List[UInt8]
    var checkpoint_sha256: List[UInt8]
    var checkpoint_seconds: List[Float64]
    var expected_mismatch: List[UInt8]
    var total_bytes: List[Float32]
    var n: Int
    var count: Int

    def __init__(out self):
        self.step = List[Int64]()
        self.state = List[UInt8]()
        self.total_sha256 = List[UInt8]()
        self.losses = List[Float64]()
        self.shards = 0
        self.hash_scheme = List[UInt8]()
        self.state_sha256 = List[UInt8]()
        self.gradient_sha256 = List[UInt8]()
        self.lr_f32_hex = List[UInt8]()
        self.losses_f32_hex = List[UInt8]()
        self.hash_seconds = List[Float64]()
        self.seconds = List[Float64]()
        self.checkpoint_path = List[UInt8]()
        self.checkpoint_sha256 = List[UInt8]()
        self.checkpoint_seconds = List[Float64]()
        self.expected_mismatch = List[UInt8]()
        self.total_bytes = List[Float32]()
        self.n = 0
        self.count = 0


struct CrossWorkerCell(Movable):
    """One Worker (the door's `CrossWorkerOwner`): its admitted configuration (`w`), the family-77 handles of its
    BatchFeed, LearningRateTable (0 none) and trainer (0: its own), the trainer it built from `state` (its cell's
    address, freed with it), the texts of its policy, and its events."""
    var w: CrossWorkerState
    var batches: Int
    var rates: Int
    var trainer: Int
    var own_trainer: Int
    var log_path: String
    var has_log: Bool
    var checkpoint_dir: String
    var has_checkpoint_dir: Bool
    var events: WorkerEvents
    var drained: WorkerEvents
    var witness_p: List[Float32]
    var witness_m: List[Float32]
    var witness_v: List[Float32]
    var witness_flags: List[Int32]
    # lane w776 (the saved parts): the words, scalars and texts of one save or one load
    var saved: List[Int64]
    var saved_scalars: List[Float64]
    var saved_text: List[UInt8]

    def __init__(out self, var w: CrossWorkerState):
        self.w = w^
        self.saved = List[Int64]()
        self.saved_scalars = List[Float64]()
        self.saved_text = List[UInt8]()
        self.batches = 0
        self.rates = 0
        self.trainer = 0
        self.own_trainer = 0
        self.log_path = String("")
        self.has_log = False
        self.checkpoint_dir = String("")
        self.has_checkpoint_dir = False
        self.events = WorkerEvents()
        self.drained = WorkerEvents()
        self.witness_p = List[Float32]()
        self.witness_m = List[Float32]()
        self.witness_v = List[Float32]()
        self.witness_flags = List[Int32]()


comptime CrossWorkerPtr = MutPointer[CrossWorkerCell, MutUntrackedOrigin]


def cross_worker_cell(address: Int) raises -> CrossWorkerPtr:
    if address == 0:
        raise Error("RuntimeError: mojolearn core: a Worker state holds no worker")
    return CrossWorkerPtr(unsafe_from_address=address)


def cross_worker_free(address: Int):
    if address == 0:
        return
    var c = CrossWorkerPtr(unsafe_from_address=address)
    cross_trainer_free(c[].own_trainer)
    c.unsafe_deinit_pointee()
    c.unsafe_free()


def _hex64(text: String) -> Bool:
    var view = text.as_bytes()
    if len(view) != 64:
        return False
    for k in range(64):  # small-loop(64 hex characters of one configured digest)
        var ch = Int(view[k])
        if not (ch >= 48 and ch <= 57) and not (ch >= 97 and ch <= 102):
            return False
    return True


def _less(a: String, b: String) -> Bool:
    """Code-point order (Python's sorted of str keys)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    for i in range(min(len(x), len(y))):  # small-loop(the bytes of two short keys)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def cross_worker_expected(mut w: CrossWorkerState, text: String) raises:
    """`expected_commits` (the door's `cross_vendor_commit_configuration` :936-982): the C form of the list of dicts
    is its JSON text (an array of objects); every check in the door's order and words; the keys of a row ascending."""
    var raw = List[UInt8](capacity=text.byte_length())
    var view = text.as_bytes()
    for i in range(len(view)):  # cpu-route: one copy of the bounded configuration text, once per construction
        raw.append(view[i])
    var doc = JsonDoc()
    var root = -1
    try:
        root = json_parse(doc, raw)
    except:
        raise Error("ValueError: expected_commits requires list, tuple or range; Python iteration hooks are not accepted")
    if json_kind(doc, root) != JSON_ARRAY:
        raise Error("ValueError: expected_commits requires list, tuple or range; Python iteration hooks are not accepted")
    var registered = List[Int]()
    for i in range(json_count(doc, root)):  # driver-loop: over explicit expected committed hashes
        var row = json_item(doc, root, i)
        var step_node = json_member(doc, row, "step")
        if json_kind(doc, row) != JSON_OBJECT or step_node < 0:
            raise Error("ValueError: cross_vendor: expected commits require step and state or total_sha256")
        if json_kind(doc, step_node) != JSON_NUMBER:
            raise Error("ValueError: expected step requires a native int; Python conversion hooks are not accepted")
        var step = json_number_int(doc, step_node)
        var repeated = False
        for j in range(len(registered)):  # small-loop(expected steps admitted so far)
            repeated = repeated or registered[j] == step
        if step < 1 or repeated:
            raise Error("ValueError: cross_vendor: expected commit steps must be unique and positive")
        var keys = doc.names[row].copy()
        if len(keys) < 2:
            raise Error("ValueError: cross_vendor: expected commits require state or total_sha256")
        var order = List[Int]()
        for k in range(len(keys)):  # small-loop(a row's handful of keys, ascending)
            order.append(k)
            var j = len(order) - 1
            while j > 0 and _less(keys[order[j]], keys[order[j - 1]]):  # small-loop(keys placed so far)
                var held = order[j - 1]
                order[j - 1] = order[j]
                order[j] = held
                j -= 1
        for k in range(len(order)):  # small-loop(expected commit fields of one configured row)
            var key = keys[order[k]].copy()
            if key == "step":
                continue
            var node = json_member(doc, row, key)
            var value = String("")
            if key == "losses_f32_hex":
                if json_kind(doc, node) != JSON_ARRAY:
                    raise Error("ValueError: expected loss words requires list, tuple or range; Python iteration hooks are not accepted")
                for q in range(json_count(doc, node)):  # driver-loop: over logical shard loss words of one row
                    var item = json_item(doc, node, q)
                    if json_kind(doc, item) != JSON_STRING:
                        raise Error("ValueError: expected loss word requires str; Python string hooks are not accepted")
                    var word = json_string(doc, item)
                    if word.byte_length() != 8:
                        raise Error("ValueError: cross_vendor: expected loss words must have eight hexadecimal characters")
                    if q != 0:
                        value += ","
                    value += word
            elif key == "lr_f32_hex":
                if json_kind(doc, node) != JSON_STRING:
                    raise Error("ValueError: expected learning-rate word requires str; Python string hooks are not accepted")
                value = json_string(doc, node)
                if value.byte_length() != 8:
                    raise Error("ValueError: cross_vendor: expected learning-rate word must have eight hexadecimal characters")
            elif key == "hash_scheme":
                if json_kind(doc, node) != JSON_STRING:
                    raise Error("ValueError: expected hash scheme requires str; Python string hooks are not accepted")
                value = json_string(doc, node)
            else:
                if key != "state" and key != "total_sha256" and key != "state_sha256" and key != "gradient_sha256":
                    raise Error("ValueError: cross_vendor: unknown expected commit field")
                if json_kind(doc, node) != JSON_STRING:
                    raise Error("ValueError: expected hash requires str; Python string hooks are not accepted")
                value = json_string(doc, node)
                if not _hex64(value):
                    raise Error("ValueError: cross_vendor: expected hashes must have 64 hexadecimal characters")
            w.expected_step.append(step)
            w.expected_key.append(key^)
            w.expected_value.append(value^)
        registered.append(step)


def cross_worker_new(var w: CrossWorkerState) -> Int:
    """A new worker cell (the member admitted every word in the door's order: core/cross_vendor_member.mojo
    `_worker_new`)."""
    var p = unsafe_alloc[CrossWorkerCell](1)
    p.unsafe_write(CrossWorkerCell(w^))
    return Int(p)


def _events_append(c: CrossWorkerPtr, checkpoint_path: String, checkpoint_sha: String, checkpoint_seconds: Float64,
                   seconds: Float64):
    """The committed event (the door's `cross_vendor_commit` dict), appended once per step."""
    ref ev = c[].events
    ref w = c[].w
    var retain = w.retain
    if ev.count == 0:
        ev.shards = len(w.commit_losses)
        ev.n = w.n
    ev.step.append(Int64(w.commit_step))
    _text_block(ev.state, w.commit_state)
    _text_block(ev.total_sha256, w.commit_total_hash if w.commit_has_total_hash else String(""))
    for i in range(len(w.commit_losses)):  # driver-loop: over logical shard loss metadata
        ev.losses.append(w.commit_losses[i])
        _text_block(ev.losses_f32_hex, w.commit_loss_words[i])
    _text_block(ev.hash_scheme, cross_scheme_name(w.scheme))
    _text_block(ev.state_sha256, w.commit_state_sha)
    _text_block(ev.gradient_sha256, w.commit_gradient_sha if w.commit_has_gradient_sha else String(""))
    _text_block(ev.lr_f32_hex, w.commit_lr_word)
    ev.hash_seconds.append(w.commit_hash_seconds)
    ev.seconds.append(seconds)
    _text_block(ev.checkpoint_path, checkpoint_path)
    _text_block(ev.checkpoint_sha256, checkpoint_sha)
    ev.checkpoint_seconds.append(checkpoint_seconds)
    _text_block(ev.expected_mismatch, w.commit_mismatch)
    if retain and w.n > 0:
        # one copy of the applied total, only when the caller asked to keep it (the door's `total_bytes`)
        var at = len(ev.total_bytes)
        ev.total_bytes.resize(at + w.n, Float32(0))
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(ev.total_bytes.unsafe_ptr()) + at * 4),
                      src=_U8P(unsafe_from_address=w.applied_address), count=w.n * 4)
    ev.count += 1


def _json_put(mut line: List[UInt8], text: String):
    var view = text.as_bytes()
    for b in range(len(view)):  # small-loop(the bytes of one short piece of a log line)
        line.append(view[b])


def _json_text_or_null(mut line: List[UInt8], present: Bool, text: String):
    if present:
        json_escape_into(line, text)
    else:
        _json_put(line, "null")


def cross_worker_log_line(w: CrossWorkerState, has_checkpoint: Bool, checkpoint_path: String,
                          checkpoint_seconds: Float64, checkpoint_sha: String, seconds: Float64) raises -> List[UInt8]:
    """The door's log line of one event (`cross_vendor_log(path, row_without_gradient(event))`: `_transport_json`,
    keys sorted, no spaces, ASCII, floats in Python's repr): `seconds` is absent from a refused (mismatch) row, the
    checkpoint keys only with a checkpoint."""
    var line = List[UInt8]()
    _json_put(line, "{")
    if has_checkpoint:
        _json_put(line, "\"checkpoint_path\":")
        json_escape_into(line, checkpoint_path)
        _json_put(line, ",\"checkpoint_seconds\":" + schema_float_repr(checkpoint_seconds) + ",\"checkpoint_sha256\":")
        json_escape_into(line, checkpoint_sha)
        _json_put(line, ",")
    var mismatch = w.commit_mismatch.byte_length() > 0
    if mismatch:
        _json_put(line, "\"expected_mismatch\":")
        json_escape_into(line, w.commit_mismatch)
        _json_put(line, ",")
    _json_put(line, "\"gradient_sha256\":")
    _json_text_or_null(line, w.commit_has_gradient_sha, w.commit_gradient_sha)
    _json_put(line, ",\"hash_scheme\":")
    json_escape_into(line, cross_scheme_name(w.scheme))
    _json_put(line, ",\"hash_seconds\":" + schema_float_repr(w.commit_hash_seconds) + ",\"losses\":[")
    for i in range(len(w.commit_losses)):  # driver-loop: over logical shard loss metadata
        if i != 0:
            line.append(UInt8(44))
        _json_put(line, schema_float_repr(w.commit_losses[i]))
    _json_put(line, "],\"losses_f32_hex\":[")
    for i in range(len(w.commit_loss_words)):  # driver-loop: over logical shard loss words
        if i != 0:
            line.append(UInt8(44))
        json_escape_into(line, w.commit_loss_words[i])
    _json_put(line, "],\"lr_f32_hex\":")
    json_escape_into(line, w.commit_lr_word)
    if not mismatch:
        _json_put(line, ",\"seconds\":" + schema_float_repr(seconds))
    _json_put(line, ",\"state\":")
    json_escape_into(line, w.commit_state)
    _json_put(line, ",\"state_sha256\":")
    json_escape_into(line, w.commit_state_sha)
    _json_put(line, ",\"step\":" + String(w.commit_step) + ",\"total_sha256\":")
    _json_text_or_null(line, w.commit_has_total_hash, w.commit_total_hash)
    _json_put(line, "}\n")
    return line^


def _zfill8(step: Int) -> String:
    var text = String(step)
    while text.byte_length() < 8:  # small-loop(at most eight padding digits)
        text = "0" + text
    return text^


def cross_log_append(path: String, line: List[UInt8]) raises:
    """Append one line to a log (the door opens with 'ab', writes, closes: one write per row). Shared by the
    Coordinator (core/cross_vendor_member.mojo) and the Worker."""
    var flags = 0x441  # O_WRONLY | O_CREAT | O_APPEND (Linux)
    comptime if CompilationTarget.is_macos():
        flags = 0x209  # O_WRONLY | O_CREAT | O_APPEND (Darwin)
    var owned = path.copy()
    var fd = Int(external_call["open", c_int, num_fixed_args=2](owned.as_c_string_span().ptr(), c_int(flags),
                                                                 c_uint(438)))
    if fd < 0:
        posix_failure("open " + path, posix_errno())
    var written = external_call["write", Int](c_int(fd), line.unsafe_ptr(), len(line))
    var number = posix_errno()
    posix_close(fd)
    _ = len(line)
    _ = owned^
    if written != len(line):
        if written < 0:
            posix_failure("write " + path, number)
        raise Error("ValueError: cross_vendor: short event log write")


def _commit(c: CrossWorkerPtr, t: CrossTrainerPtr) raises:
    """PACK the step RUN just committed (the door's `cross_vendor_commit` :1095-1192): the event, the configured
    expectation's refusal (after the event and its log line), the checkpoint archive and the log line."""
    var nan = nan_f64()  # the one float64 NaN word, a constant
    if c[].w.commit_mismatch.byte_length() != 0:
        _events_append(c, String(""), String(""), nan, nan)
        if c[].has_log:
            cross_log_append(c[].log_path, cross_worker_log_line(c[].w, False, String(""), 0.0, String(""), 0.0))
        raise Error("CrossVendorMismatch: committed " + c[].w.commit_mismatch + " differs from the configured "
                    + "expectation at step " + String(c[].w.commit_step))
    var has_checkpoint = False
    var checkpoint_path = String("")
    var checkpoint_sha = String("")
    var checkpoint_seconds = nan
    ref w = c[].w
    if w.commit_checkpoint:
        var checkpoint_start = transport_clock()
        # the archive's metadata: the trainer's admitted state at this step (the four arrays are the witness buffers
        # RUN just wrote); the archive's own admission runs in the codec (`byte_binary_state_check`)
        _publish(t)
        ref given = c[].checkpoint_dir
        var end = given.byte_length()
        var given_bytes = given.as_bytes()
        while end > 0 and given_bytes[end - 1] == UInt8(ord("/")):  # small-loop(trailing separators)
            end -= 1
        var directory = String(given[byte=0:end])
        checkpoint_path = directory + "/ckpt_" + _zfill8(w.commit_step) + ".blm"
        checkpoint_sha = byte_binary_checkpoint_write(checkpoint_path, t[].meta, t[].shape, w.snapshot[0], w.snapshot[1],
                                                      w.snapshot[2], w.snapshot[3])
        checkpoint_seconds = transport_clock() - checkpoint_start
        has_checkpoint = True
    var seconds = transport_clock() - c[].w.step_started
    _events_append(c, checkpoint_path, checkpoint_sha, checkpoint_seconds, seconds)
    if c[].has_log:
        cross_log_append(c[].log_path, cross_worker_log_line(c[].w, has_checkpoint, checkpoint_path,
                                                             checkpoint_seconds, checkpoint_sha, seconds))


def _connect(w: CrossWorkerState) raises -> Int:
    """The door's `cross_vendor_worker_connect` (:1077-1092): connect, retried every 2 s until connect_timeout."""
    var deadline = transport_clock() + w.connect_timeout
    while True:  # driver-loop: over native connection retries within the configured deadline
        try:
            return cross_socket_open(w.host, w.port, 30.0, False)
        except error:
            if String(error).startswith("InterruptedError:"):
                raise error^
            if transport_clock() > deadline:
                raise error^
            _cross_nap(2.0)


def cross_worker_run(c: CrossWorkerPtr, t: CrossTrainerPtr, feed: CrossFeed, has_rates: Bool, rates: CrossRates) raises -> Int:
    """Worker.run() (the door's `cross_vendor_worker_run` :1231-1308 and `_cross_worker_serve` :1201-1228): the feed and
    the rates (read once per run), the witness export (opens the trainer's session), the connection and hello
    (retried every 5 s until connect_timeout), the command loop, then the committed count."""
    ref w = c[].w
    w.feed.address = feed.address
    w.feed.steps = feed.steps
    w.feed.shards = feed.shards
    w.feed.batch = feed.batch
    w.feed.width = feed.width
    w.feed.start = feed.start
    w.has_rates = has_rates
    if has_rates:
        w.rates.values = rates.values.copy()
        w.rates.start = rates.start
    var n = t[].session.n_total
    var nt = t[].session.n_tensors
    # the witness buffers every later step is exported into (allocated once per run, the door's export_raw)
    c[].witness_p = List[Float32](length=n, fill=0.0)
    c[].witness_m = List[Float32](length=n, fill=0.0)
    c[].witness_v = List[Float32](length=n, fill=0.0)
    c[].witness_flags = List[Int32](length=nt, fill=0)
    var snapshot: List[Int] = [Int(c[].witness_p.unsafe_ptr()), Int(c[].witness_m.unsafe_ptr()),
                               Int(c[].witness_v.unsafe_ptr()), Int(c[].witness_flags.unsafe_ptr())]
    cross_trainer_open(t)
    parallel_session_export(t[].session, 0, False, snapshot)
    cross_worker_begin(w, n, nt, snapshot^)
    var deadline = transport_clock() + w.connect_timeout
    var fd = -1
    while True:  # driver-loop: over initial tunnel handshakes within the retry deadline
        var attempt = _connect(w)
        try:
            w.fd = attempt
            w.socket_timeout = w.timeout
            cross_worker_hello(w, t[].session.completed)
            fd = attempt
            break
        except error:
            posix_close(attempt)
            if String(error).startswith("InterruptedError:"):
                cross_worker_end(w)
                raise error^
            if transport_clock() > deadline:
                cross_worker_end(w)
                raise error^
            _cross_nap(5.0)
    var fold = cross_fold_entry()
    try:
        var first = True
        while True:  # driver-loop: over native coordinator commands until completion
            if first:
                first = False  # the hello already received the first command
            else:
                cross_worker_receive(w)
            var code = cross_worker_command(w, t[].session)
            if code == CROSS_DONE:
                break
            if code == CROSS_HOST_FOLD:
                cross_worker_host_fold_with(w, fold)
            elif code == CROSS_COMMIT:
                _commit(c, t)
            cross_worker_reply(w)
    except error:
        posix_close(fd)
        cross_worker_end(w)
        raise error^
    posix_close(fd)
    var committed = w.committed
    cross_worker_end(w)
    return committed


def _put_events(call: _CallPtr, ev: WorkerEvents) raises:
    """drain_events' RESULT: the events' parallel arrays (module note of core/schema/cross_vendor.json)."""
    var rows = ev.count
    _put(call, "step", MemberMatrix(Int(ev.step.unsafe_ptr()), 1, rows, MEMBER_I64), 1)
    _put_texts(call, "state", ev.state)
    _put_texts(call, "total_sha256", ev.total_sha256)
    _put(call, "losses", MemberMatrix(Int(ev.losses.unsafe_ptr()), rows, ev.shards, MEMBER_F64), 2)
    _put_texts(call, "hash_scheme", ev.hash_scheme)
    _put_texts(call, "state_sha256", ev.state_sha256)
    _put_texts(call, "gradient_sha256", ev.gradient_sha256)
    _put_texts(call, "lr_f32_hex", ev.lr_f32_hex)
    _put_texts(call, "losses_f32_hex", ev.losses_f32_hex)
    _put(call, "hash_seconds", MemberMatrix(Int(ev.hash_seconds.unsafe_ptr()), 1, rows, MEMBER_F64), 1)
    _put(call, "seconds", MemberMatrix(Int(ev.seconds.unsafe_ptr()), 1, rows, MEMBER_F64), 1)
    _put_texts(call, "checkpoint_path", ev.checkpoint_path)
    _put_texts(call, "checkpoint_sha256", ev.checkpoint_sha256)
    _put(call, "checkpoint_seconds", MemberMatrix(Int(ev.checkpoint_seconds.unsafe_ptr()), 1, rows, MEMBER_F64), 1)
    _put_texts(call, "expected_mismatch", ev.expected_mismatch)
    var kept = rows if len(ev.total_bytes) > 0 else 0
    _put(call, "total_bytes", MemberMatrix(Int(ev.total_bytes.unsafe_ptr()), kept, ev.n if kept > 0 else 0, MEMBER_F32), 2)


def cross_worker_drain(c: CrossWorkerPtr, call: _CallPtr) raises:
    """drain_events(): the events since the last drain, then none (Python's list emptied)."""
    c[].drained = WorkerEvents()
    swap(c[].drained, c[].events)
    _put_events(call, c[].drained)


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   a Worker  part 0 int64 [committed, the event count, its shards, its n, whether it owns its trainer; and of an owned one:
#             device, n_total, n_tensors, has_model_shape, mode, completed, kind, nesterov, the ten shape words]; part 1
#             float64 the owned trainer's scalars, its rate the one in effect; part 2 text its profile and schedule; parts
#             3 .. 6 its parameters, m, v, flags; then the sixteen arrays of the events no drain has taken
# A Worker over `trainer` steps that trainer, a state saved beside it; one over `state` owns the trainer it made, which no
# parameter names after its first step: it is always saved. A run opens its connection anew, so nothing of one is lost.

comptime _WK_SAVED_EVENTS = 7
comptime CROSS_WORKER_PARTS = 23
comptime _WK_SAVED_OWNED = 13  # the words of an owned trainer before its shape


def cross_worker_holds(c: CrossWorkerPtr) -> Bool:
    """Whether a Worker holds more than its settings (the states they name included)."""
    return c[].own_trainer != 0 or c[].w.committed != 0 or c[].events.count != 0


def cross_worker_saved_drop(c: CrossWorkerPtr):
    """The save or the load is over: its scratch goes."""
    c[].saved = List[Int64]()
    c[].saved_scalars = List[Float64]()
    c[].saved_text = List[UInt8]()


def cross_worker_export_saved(c: CrossWorkerPtr, part: Int) raises -> MemberMatrix:
    """Part `part` of a Worker (section note). An owned trainer's state comes down once (`cross_trainer_weights`)."""
    var owned = c[].own_trainer != 0
    if part == 0:
        var words: List[Int64] = [Int64(c[].w.committed), Int64(c[].events.count), Int64(c[].events.shards),
                                  Int64(c[].events.n), Int64(1 if owned else 0)]
        var scalars = List[Float64]()
        var texts = List[String]()
        if owned:
            var t = cross_trainer(c[].own_trainer)
            ref data = t[].meta
            var more: List[Int64] = [Int64(t[].session.devices[0]), Int64(data.n_total), Int64(data.n_tensors),
                                     Int64(1 if data.has_model_shape else 0), Int64(data.mode),
                                     Int64(t[].session.completed), Int64(data.kind), Int64(data.nesterov)]
            words.extend(more^)
            for i in range(len(data.shape)):  # small-loop(the ten shape words)
                words.append(Int64(data.shape[i]))
            scalars = data.scalars.copy()
            scalars[PARALLEL_SCALAR_LR] = t[].session.scalars[PARALLEL_SCALAR_LR]
            texts.append(data.profile.copy())
            texts.append(data.schedule.copy())
        c[].saved_text = saved_texts(texts)
        swap(c[].saved, words)
        swap(c[].saved_scalars, scalars)
        return saved_row_i64(c[].saved)
    if part == 1:
        return walk_row_f64(c[].saved_scalars)
    if part == 2:
        return saved_row_u8(c[].saved_text)
    if part < _WK_SAVED_EVENTS:
        if not owned:
            return MemberMatrix(0, 0, 0, MEMBER_I32 if part == 6 else MEMBER_F32)
        return cross_trainer_weights(c[].own_trainer, part - 3)
    ref ev = c[].events
    var which = part - _WK_SAVED_EVENTS
    if which == 0:
        return saved_row_i64(ev.step)
    if which == 1:
        return saved_row_u8(ev.state)
    if which == 2:
        return saved_row_u8(ev.total_sha256)
    if which == 3:
        return walk_row_f64(ev.losses)
    if which == 4:
        return saved_row_u8(ev.hash_scheme)
    if which == 5:
        return saved_row_u8(ev.state_sha256)
    if which == 6:
        return saved_row_u8(ev.gradient_sha256)
    if which == 7:
        return saved_row_u8(ev.lr_f32_hex)
    if which == 8:
        return saved_row_u8(ev.losses_f32_hex)
    if which == 9:
        return walk_row_f64(ev.hash_seconds)
    if which == 10:
        return walk_row_f64(ev.seconds)
    if which == 11:
        return saved_row_u8(ev.checkpoint_path)
    if which == 12:
        return saved_row_u8(ev.checkpoint_sha256)
    if which == 13:
        return walk_row_f64(ev.checkpoint_seconds)
    if which == 14:
        return saved_row_u8(ev.expected_mismatch)
    return walk_row_f32(ev.total_bytes)


def cross_worker_import_saved(c: CrossWorkerPtr, x: MemberMatrix, part: Int, last: Bool) raises:
    """Part `part` into the Worker the load made (section note): the last checks the events against their count and makes
    the owned trainer, as a construction makes it from a trainer's state (`cross_trainer_new`)."""
    var owner = String("Worker")
    if last != (part == CROSS_WORKER_PARTS - 1) or part >= CROSS_WORKER_PARTS:
        raise saved_damaged(owner, "it has not its " + String(CROSS_WORKER_PARTS) + " parts")
    ref ev = c[].events
    var which = part - _WK_SAVED_EVENTS
    if part == 0:
        c[].saved = walk_take_i64(x, owner, "words")
    elif part == 1:
        c[].saved_scalars = walk_take_f64(x, owner, "scalars")
    elif part == 2:
        c[].saved_text = saved_take_u8(x, owner, "texts")
    elif part == 3:
        c[].witness_p = walk_take_f32(x, owner, "parameters")
    elif part == 4:
        c[].witness_m = walk_take_f32(x, owner, "m")
    elif part == 5:
        c[].witness_v = walk_take_f32(x, owner, "v")
    elif part == 6:
        c[].witness_flags = walk_take_i32(x, owner, "flags")
    elif which == 0:
        ev.step = walk_take_i64(x, owner, "events")
    elif which == 1:
        ev.state = saved_take_u8(x, owner, "events")
    elif which == 2:
        ev.total_sha256 = saved_take_u8(x, owner, "events")
    elif which == 3:
        ev.losses = walk_take_f64(x, owner, "events")
    elif which == 4:
        ev.hash_scheme = saved_take_u8(x, owner, "events")
    elif which == 5:
        ev.state_sha256 = saved_take_u8(x, owner, "events")
    elif which == 6:
        ev.gradient_sha256 = saved_take_u8(x, owner, "events")
    elif which == 7:
        ev.lr_f32_hex = saved_take_u8(x, owner, "events")
    elif which == 8:
        ev.losses_f32_hex = saved_take_u8(x, owner, "events")
    elif which == 9:
        ev.hash_seconds = walk_take_f64(x, owner, "events")
    elif which == 10:
        ev.seconds = walk_take_f64(x, owner, "events")
    elif which == 11:
        ev.checkpoint_path = saved_take_u8(x, owner, "events")
    elif which == 12:
        ev.checkpoint_sha256 = saved_take_u8(x, owner, "events")
    elif which == 13:
        ev.checkpoint_seconds = walk_take_f64(x, owner, "events")
    elif which == 14:
        ev.expected_mismatch = saved_take_u8(x, owner, "events")
    else:
        ev.total_bytes = walk_take_f32(x, owner, "events")
    if not last:
        return
    var words = c[].saved.copy()
    if len(words) < 5:
        raise saved_damaged(owner, "its words are short")
    for k in range(5):  # small-loop(the first words)
        if words[k] < 0 or words[k] > 2147483647:
            raise saved_damaged(owner, "word " + String(k) + " is " + String(Int(words[k])))
    var count = Int(words[1])
    var losses = count * Int(words[2])
    var texts_whole = True
    if (len(ev.step) != count or len(ev.losses) != losses or len(ev.hash_seconds) != count or len(ev.seconds) != count
            or len(ev.checkpoint_seconds) != count
            or (len(ev.total_bytes) != 0 and len(ev.total_bytes) != count * Int(words[3]))):
        texts_whole = False
    texts_whole = (texts_whole and _texts_are(ev.state, count) and _texts_are(ev.total_sha256, count)
                   and _texts_are(ev.hash_scheme, count) and _texts_are(ev.state_sha256, count)
                   and _texts_are(ev.gradient_sha256, count) and _texts_are(ev.lr_f32_hex, count)
                   and _texts_are(ev.losses_f32_hex, losses) and _texts_are(ev.checkpoint_path, count)
                   and _texts_are(ev.checkpoint_sha256, count) and _texts_are(ev.expected_mismatch, count))
    if not texts_whole:
        raise saved_damaged(owner, "its events are not " + String(count) + " events")
    ev.count = count
    ev.shards = Int(words[2])
    ev.n = Int(words[3])
    c[].w.committed = Int(words[0])
    var owned = words[4] != 0
    if owned != (c[].trainer == 0):
        raise saved_damaged(owner, "its trainer is neither its own nor given")
    if owned:
        _own_trainer_from_saved(c, words)
    cross_worker_saved_drop(c)


def _texts_are(bytes: List[UInt8], count: Int) -> Bool:
    """`bytes` hold exactly `count` NUL-ended values. Once per text array of a loaded Worker's events."""
    return saved_texts_count(bytes) == count


def _own_trainer_from_saved(c: CrossWorkerPtr, words: List[Int64]) raises:
    """The trainer a Worker over `state` owns, made from its saved state."""
    var owner = String("Worker")
    var texts = saved_take_texts(saved_row_u8(c[].saved_text), owner, "texts")
    if len(words) != _WK_SAVED_OWNED + 10 or len(texts) != 2 or len(c[].saved_scalars) != 8:
        raise saved_damaged(owner, "its trainer's words are short")
    var numbers = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        numbers.append(Int(words[_WK_SAVED_OWNED + i]))
    var shape = byte_shape_of_words(numbers, 0)  # refused in the codec's words when it is no shape
    var n = shape.n_total()
    var nt = shape.n_tensors()
    if (Int(words[6]) != n or Int(words[7]) != nt or len(c[].witness_p) != n or len(c[].witness_m) != n
            or len(c[].witness_v) != n or len(c[].witness_flags) != nt or texts[0] != shape.profile()):
        raise saved_damaged(owner, "its trainer's arrays are not of its shape")
    if Int(words[9]) != GLOBAL_NUMERIC_MODE:
        raise Error("ValueError: mojolearn: the saved Worker's trainer was made by a library of another numeric mode")
    var data = ByteCoreData(numbers^, 0, 0, words[8] != 0, texts[0].copy(), GLOBAL_NUMERIC_MODE, True)
    data.n_total = n
    data.n_tensors = nt
    swap(data.parameters, c[].witness_p)
    swap(data.m, c[].witness_m)
    swap(data.v, c[].witness_v)
    swap(data.flags, c[].witness_flags)
    data.completed = Int(words[10])
    data.scalars = c[].saved_scalars.copy()
    data.kind = Int(words[11])
    data.nesterov = Int(words[12])
    data.schedule = texts[1].copy()
    var devices: List[Int] = [Int(words[5])]
    var made = cross_trainer_new(data^, devices, 1, True, False, 0)
    cross_trainer_free(c[].own_trainer)  # (0 in a Worker a load makes)
    c[].own_trainer = made


def cross_worker_scalars(c: CrossWorkerPtr, mut words: List[Float64]):
    words.resize(4, 0.0)
    words[0] = Float64(c[].w.committed)
    words[1] = Float64(len(c[].w.shards))
    words[2] = 1.0 if c[].w.chained else 0.0
    words[3] = 1.0 if c[].w.retain else 0.0
