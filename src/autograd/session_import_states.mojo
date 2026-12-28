# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATES import_model AND importers.onnx.read MAKE (lane nn2b2; audit w981a, 2026-12-28: moved unchanged out of
autograd/session_member.mojo, so the session member reads no importer and an importer's edit moves nnimport's key and
not nnrt's).

bindings/autograd_import_frontend_pyapi_door.mojo `_import` and bindings/autograd_reader_frontend_pyapi_door.mojo
`reader_read` in core: the states they make are family NN_SESSION's ImportedProgram (kind 2) and GraphIR (kind 3),
minted by the function entry (autograd/import_entry_nn2b2.mojo) as C states. Once per call; the import and the reader
are the core's own (autograd/import_lower.mojo onnx_import_file / onnx_import, autograd/import_reader.mojo onnx_read).
The store they mint into is autograd/session_store.mojo's named slot, the one the member reads."""
from core.member_state_entry import member_state_find
from core.native_json_value import (
    JsonDoc, json_add_int, json_add_string, json_add_array, json_add_object, json_push, json_put,
)
from sequence.exec_trait import Exec
from autograd.autograd_program_run import imported_ranks
from autograd.import_lower import OnnxImport, onnx_import, onnx_import_bytes, onnx_import_file
from autograd.import_reader import onnx_read, onnx_buffers, onnx_close
from autograd.import_refusal import import_refusal, onnx_reader_refusal
from autograd.ops_api import ops_session, ops_session_close
from autograd.session_graph import graph_blocks_of
from autograd.session_parts import _json_text, _open_session, _session_ptr
from autograd.session_store import SessionSlot, _STORE, _SlotPtr
from autograd.session_words import (
    SESSION_FAMILY, SESSION_KIND_SESSION, SESSION_KIND_IMPORTED, SESSION_KIND_GRAPH,
)


def _dims_json(mut doc: JsonDoc, dims: List[Int]) -> Int:
    var arr = json_add_array(doc)
    for k in range(len(dims)):  # small-loop(a shape's axes)
        json_push(doc, arr, json_add_int(doc, dims[k]))
    return arr


def session_member_import[E: Exec & Movable & Deinitable, KIND: Int](
    path: String, model: Span[UInt8, ImmUntrackedOrigin], given: Bool, reader: Int, label: String,
    names: List[String], dims: List[Int], session: Int,
) raises -> Int:
    """`import_model(source, *, shapes, session)`: the import into the caller's inference session (`session` its C
    handle; an optimizer of that session then trains the program), or with 0 into one of its own (Session(record=False),
    which the program owns); the ImportedProgram's member handle. `reader` a GraphIR's reader handle; 0: the model is
    `model`, a view of the caller's own bytes (`given`: lent for this call, nothing of them kept), or the file at
    `path`."""
    var sid: Int
    var session_state: Int
    if session != 0:
        var entry = member_state_find(session)
        if entry[].family != SESSION_FAMILY:
            raise Error("TypeError: import_model: session must be a mojolearn.ops.Session or None")
        session_state = entry[].state
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(session_state))
        if held[].kind != SESSION_KIND_SESSION:
            raise Error("TypeError: import_model: session must be a mojolearn.ops.Session or None")
        if _session_ptr[E](held)[].tape.is_recording():
            raise Error("ValueError: programs run in an inference session (Session(record=False))")
        sid = held[].sid
    else:
        var made_session = SessionSlot()
        made_session.kind = SESSION_KIND_SESSION
        made_session.record = False
        made_session.sid = _open_session(False)
        made_session.addr = Int(ops_session[E, KIND](made_session.sid))
        sid = made_session.sid
        session_state = _STORE.mint(made_session^)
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
        program.owns_owner = session == 0
        program.io = _json_text(doc, root)
        # audit deleted-doors-audit: the outputs declared int32 (1) in the slot's `ints` (a Session's scratch, unused
        # by a program slot), made once here and read by every run (autograd/session_program_member.mojo
        # `_program_execute`'s int_outs): no per-run parse
        for q in range(len(r.out_names)):  # driver-loop: over the graph's outputs (descriptors, once)
            program.ints.append(1 if r.out_int32[q] != 0 else 0)
        # lane w979: the declared ranks, made once here and read by every run (`_program_execute`'s ranks) and io_layout
        program.hs = imported_ranks(r.in_dims, r.out_dims)
        return _STORE.mint(program^)
    except error:
        if session == 0:  # (the caller's session stays open: a refused import left nothing in it)
            try:
                var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(session_state))
                owner[].addr = 0
                ops_session_close[E, KIND](sid)
                _ = _STORE.release(session_state)
            except:
                pass  # the first refusal is raised
        raise error^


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
