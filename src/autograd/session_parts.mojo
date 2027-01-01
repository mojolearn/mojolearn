# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE NN_SESSION MEMBER'S PARTS SHARE (audit w981a, 2026-12-28: moved unchanged out of autograd/session_member.mojo).

The family's member is one entry (autograd/session_member.mojo `session_member_v2`) over parts that change independently
and instantiate different engines, each a file and, in the split C library, a unit of its own:

  autograd/session_member.mojo          a Session's operations, the BatchSource and GraphIR methods, NEW, FREE, EXPORT
                                        (capi/split/unit_nnrt.mojo)
  autograd/session_program_member.mojo  a Program's runs, control flow, gradients and files, and Session.run
                                        (`route.second`; capi/split/unit_nnprogram.mojo)
  autograd/session_fit_member.mojo      Program.fit and fit_if (`route.third`; capi/split/unit_nnprogfit.mojo)
  autograd/session_owned_member.mojo    DistributedProgram and PartitionedProgram (`route.fourth`;
                                        capi/split/unit_nnowned.mojo)
  autograd/session_import_states.mojo   import_model's and importers.onnx.read's states (capi/split/unit_nnimport.mojo)

THE CALL OF A PART. The three entries are resolved once per route (a state's construction: autograd/
member_route_rows_nn1.mojo) and kept in the state's plan. The member, which has looked the state's slot up, hands the
part the call it was given and that slot (`session_part_call`, two words on the frame): one indirect call where the one
file made a direct one. No second lookup, no list, no copy; the part reads the call's values where they lie and
answers into the caller's MemberCall. A refusal crosses as every entry's does, in its own words.

This module holds the slot and handle helpers, the shapes of an answer, the call's readers, and the numbers of the
Program methods. No state: the store is autograd/session_store.mojo's named slot, which every part reads."""
from std.memory.alloc import unsafe_alloc
from core.batch_source_spec import BatchSourceSpec
from core.entry_table import EntryRef, entry_ref_call
from core.abi.abi_core import MemberCall, member_call_from_spans, MEMBER_OP_PREDICT
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from core.native_json_value import (
    JsonDoc, json_add_bool, json_add_int, json_add_string, json_add_object, json_put, json_write,
)
from core.result_store import ResultArray
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.execution_profile import ExecutionProfile  # w31-pa: one writer of the executor profile's JSON
from autograd.autograd_program_run import imported_input_shape
from autograd.batch_source import BatchSource, batch_source_open
from autograd.batch_source_schema import SESSION_KIND_BATCH_SOURCE
from autograd.ops_api import OpsSession, ops_session, ops_session_open, OPS_HOST, OPS_DEVICE
from autograd.program import OpsProgram, PROGRAM_IN_IDS, same_shape, shape_text
from autograd.program_io import ProgramInput
from autograd.rankn import ShapeN
from autograd.session_op_admit import SessionArgs, SessionArrays, SessionSink
from autograd.session_store import _STORE, _SlotPtr
from autograd.session_words import SESSION_FAMILY, SESSION_KIND_IMPORTED, SESSION_KIND_PROGRAM

# The queries of the Program methods (core/schema/nn_session.json), clear of the door's _SOP_* codes (1 .. 1439): one
# number per Python method.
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

#: the owned programs' two operations that are no method (autograd/session_owned_member.mojo): an export block into the
#: call's `dst`, and the quiet close of a free. Clear of every method's number
comptime SESSION_OWNED_EXPORT = -1
comptime SESSION_OWNED_CLOSE = -2

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _IntPtr = Pointer[Int, MutUntrackedOrigin]


# ---------------------------------------------------------------- the call of a part


@always_inline
def session_part_call(entry: EntryRef, operation: Int, call: _CallPtr, slot: _SlotPtr) raises:
    """One call of a part's entry (module note): the caller's MemberCall and the slot the member looked up, by address
    on this frame. No heap."""
    var words: Array[Int, 2] = [Int(call), Int(slot)]
    _ = entry_ref_call(entry, operation, Int(words.unsafe_ptr()), 2, 0, 0, 0, 0)
    # Integer addresses carry no lifetime: keep the envelope past the call.
    _ = words


def session_part_open(aa: Int, na: Int, np: Int, nf: Int) raises -> Tuple[_CallPtr, _SlotPtr]:
    """PART side: `session_part_call`'s request, the call's layout checked as a member entry checks it."""
    if na != 2:
        raise Error("RuntimeError: neural session part: the request layout differs")
    var address = member_call_from_spans(MEMBER_OP_PREDICT, aa, 1, np, nf)
    return (_CallPtr(unsafe_from_address=address),
            _SlotPtr(unsafe_from_address=_IntPtr(unsafe_from_address=aa)[unsafe_offset=1]))


@always_inline
def session_call_query(call: _CallPtr) -> Int:
    """The method's number (`call.block`)."""
    var query = call[].block
    if query > 10000:
        # a Python alias with its own parameter names (repeat -> tile, fft2 .. irfft2 -> fftn .. irfftn: ops.py
        # 2934, 3456-3510): the schema gives it 10000 + the door's code so its view keeps its own names; the
        # operation is the one of that code
        query -= 10000
    return query


@always_inline
def session_call_arrays(call: _CallPtr) -> SessionArrays:
    """The call's array block, read in place."""
    var arrays = SessionArrays(call[].arrays, call[].array_count, call[].array_ranks, call[].array_shapes,
                               call[].array_dtypes)
    arrays.keys = call[].array_keys
    return arrays


@always_inline
def session_call_sink(call: _CallPtr) -> SessionSink:
    """Where the call's outputs go."""
    return SessionSink(call[].dsts, call[].dst_count, call[].dst_ranks, call[].dst_shapes, call[].dst_dtypes,
                       call[].result_sink)


@always_inline
def session_call_answer(call: _CallPtr, sink: SessionSink):
    """The scalar and the state outputs of a method, into the caller's MemberCall."""
    call[].value = sink.value
    call[].out_state = sink.out_state
    call[].out_state_kind = sink.out_state_kind
    # lane nn1b (WIRING W1): the later NEW states of the call (load_control), read by the core's mint after it
    call[].out_states = sink.more_states
    call[].out_state_count = sink.more_count


# ---------------------------------------------------------------- slots and handles


def _open_session(record: Bool) raises -> Int:
    """A new session on this library's column (the executor pair of the member's module note), its id."""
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


def _sized_alone(slot: _SlotPtr, what: String) raises:
    """Refuses, for the caller `what`, a Program mapped by vmap without axis_size (lane w1341): it has no recorded shapes
    until a run's arrays say its count of units. One length test for every other program, once a public call."""
    if len(slot[].vmap_steps) > 0:
        raise Error("ValueError: " + what + ": this Program was mapped by vmap without axis_size, so its count of units is "
                    + "read from the arrays of each run and it has no recorded shapes; give vmap axis_size for a Program "
                    + "that is saved, inspected, differentiated or handed on")


def vmap_made_free[E: Exec & Movable & Deinitable](s: Pointer[OpsSession[E], MutUntrackedOrigin], slot: _SlotPtr) raises:
    """Frees the programs a Program mapped without axis_size made for the counts of units its runs met (lane w1341;
    autograd/program_vmap_open.mojo). Once, at the Program's own free."""
    var width = 1 + vmap_maps(slot)
    for at in range(0, len(slot[].vmap_made), width):  # small-loop(the kept counts: a handful)
        s[].program_free(slot[].vmap_made[at])
    slot[].vmap_made.clear()


def vmap_maps(slot: _SlotPtr) -> Int:
    """How many maps stand on a Program mapped without axis_size: the first word of its steps (lane w1341)."""
    return slot[].vmap_steps[0] if len(slot[].vmap_steps) > 0 else 0


def _program_of_handle(handle: Int, what: String, unsized: Bool = False) raises -> _SlotPtr:
    """The Program slot a C state handle names (an ESTIMATOR value: `scan`'s cell, `custom_op`'s programs, a
    condition): resolved through the C state table once per call, then this store (no lock of the C table).
    `unsized` (lane w1341): the caller reads the count of units of a program mapped without axis_size from its arrays
    (autograd/program_vmap_open.mojo `vmap_sized`); every other caller is refused such a program here, in words."""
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
    if not unsized:
        _sized_alone(slot, what)
    return slot


def _program_component(handle: Int, owner: Int, what: String) raises -> Int:
    """`_component` (bindings/autograd_program_public_dispatch_pyapi_pack.mojo): a Program of the same session."""
    var slot = _program_of_handle(handle, what)
    if slot[].owner != owner:
        raise Error("ValueError: control and training components must belong to the same session")
    return slot[].pid


def _source_of_handle(handle: Int, what: String) raises -> _SlotPtr:
    """The BatchSource slot a C state handle names (`source=`)."""
    var entry = member_state_find(handle)
    if entry[].family != SESSION_FAMILY:
        raise Error("TypeError: " + what + " takes a mojolearn.ops.BatchSource")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(entry[].state))
    if slot[].kind != SESSION_KIND_BATCH_SOURCE:
        raise Error("TypeError: " + what + " takes a mojolearn.ops.BatchSource")
    return slot


def _need_sealed(spec: BatchSourceSpec, who: String) raises:
    """bindings/batch_source_pyapi_door.mojo `_need_sealed`."""
    if not spec.sealed:
        raise Error("ValueError: " + who + ": the shard index under " + spec.path + " records no content digest, "
                    + "so a resume could not tell these shards from other data of the same shape; call "
                    + "BatchSource.seal(path) once after writing the shards, then open the source again")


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


# ---------------------------------------------------------------- values in and out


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


def _json_text(doc: JsonDoc, root: Int) raises -> String:
    var bytes = List[UInt8]()
    json_write(doc, root, bytes)
    return String(from_utf8=Span(bytes))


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
    # lane w1176: how many launches the executor took while it counted (every operation code's calls: a host and a device
    # executor count a launch at the same door, `Exec.launch`), so that a test of a fused chain states one launch for
    # its steps. Before `sync_calls`, which stays the document's last word. Once a report: a walk over the codes seen
    var launches = 0
    for k in range(len(p.calls)):  # driver-loop: over diagnostic operation codes, once a report
        launches += p.calls[k]
    json_put(doc, d, "launches", json_add_int(doc, launches))
    json_put(doc, d, "sync_calls", json_add_int(doc, p.sync_calls))
    return d
