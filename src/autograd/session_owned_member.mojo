# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DistributedProgram AND PartitionedProgram AS A PART OF THE NN_SESSION MEMBER (audit w981a, 2026-12-28: the member's
statements over autograd/owned_program_member.mojo, moved unchanged out of autograd/session_member.mojo;
autograd/session_parts.mojo THE CALL OF A PART): their makes (Program.distribute / partition, Session.load_distributed /
load_partitioned), their methods, their export blocks and the quiet close of a free. One entry, `session_owned_v1`, the
state's `route.fourth`: once per make, method, attribute read or free; the drivers' loops run inside it. No state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from autograd.owned_program_member import owned_open, owned_load, owned_close, owned_method, owned_export
from autograd.program_export_views import (
    OWNED_KIND_DISTRIBUTED, OWNED_KIND_PARTITIONED, OWNED_Q_DISTRIBUTE, OWNED_Q_PARTITION, OWNED_Q_LOAD_DISTRIBUTED,
    OWNED_Q_CLOSE, owned_class_name,
)
from autograd.session_op_admit import SessionArgs, SessionSink
from autograd.session_parts import (
    SESSION_OWNED_EXPORT, SESSION_OWNED_CLOSE, session_part_open, session_call_arrays, session_call_sink,
    session_call_answer, _owner_slot, _sized_alone,
)
from autograd.session_store import SessionSlot, _STORE, _SlotPtr
from autograd.session_words import SESSION_KIND_SESSION, SESSION_KIND_PROGRAM, SESSION_KIND_IMPORTED


def _owned_make(slot: _SlotPtr, state: Int, query: Int, a: SessionArgs, mut sink: SessionSink) raises:
    """lane P1c2: Program.distribute / Program.partition (a Program slot) and Session.load_distributed /
    Session.load_partitioned (a Session slot): the driver's id (autograd/owned_program_member.mojo) minted as a
    DistributedProgram (kind 5) / PartitionedProgram (kind 6) state output (C55; the source program stays an
    independent snapshot, so the new state holds nothing)."""
    var kind = OWNED_KIND_DISTRIBUTED if (query == OWNED_Q_DISTRIBUTE or query == OWNED_Q_LOAD_DISTRIBUTED) else OWNED_KIND_PARTITIONED
    var id = 0
    if query == OWNED_Q_DISTRIBUTE or query == OWNED_Q_PARTITION:
        if slot[].kind != SESSION_KIND_PROGRAM and slot[].kind != SESSION_KIND_IMPORTED:
            raise Error("TypeError: only a Program or an ImportedProgram distributes or partitions")
        var owner = _owner_slot(slot)
        _sized_alone(slot, String("Program.distribute") if kind == OWNED_KIND_DISTRIBUTED else String("Program.partition"))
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


def _owned_part(operation: Int, aa: Int, na: Int, np: Int, nf: Int) raises:
    var request = session_part_open(aa, na, np, nf)
    var call = request[0]
    var slot = request[1]
    var kind = slot[].kind
    var owned = kind == OWNED_KIND_DISTRIBUTED or kind == OWNED_KIND_PARTITIONED
    if operation == SESSION_OWNED_CLOSE:
        owned_close(kind, slot[].pid)
        return
    if owned and slot[].pid == 0:
        if operation == SESSION_OWNED_EXPORT:
            raise Error("AttributeError: this " + owned_class_name(kind) + " is closed: it has no fitted state")
        raise Error("ValueError: this " + owned_class_name(kind) + " is closed")
    if operation == SESSION_OWNED_EXPORT:
        call[].dst = owned_export(kind, slot[].pid, call[].block, slot[].exported)
        return
    var a = SessionArgs(call[].values, call[].value_count)
    var sink = session_call_sink(call)
    if owned:
        slot[].exported.ready = False  # rt4r2-rest: a method may change the state: the next export gathers again
        var arrays = session_call_arrays(call)
        owned_method(kind, slot[].pid, operation, a, arrays, sink)
        if operation == OWNED_Q_CLOSE:
            slot[].pid = 0
    else:
        _owned_make(slot, call[].state, operation, a, sink)
    session_call_answer(call, sink)


def session_owned_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The owned programs' part of the NN_SESSION member (module note; the drivers choose the library's column
    themselves): `operation` the method's number, or SESSION_OWNED_EXPORT / SESSION_OWNED_CLOSE; addresses [the
    caller's MemberCall, the state's slot] (autograd/session_parts.mojo)."""
    try:
        _owned_part(operation, aa, na, np, nf)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
