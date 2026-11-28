# SPDX-License-Identifier: Apache-2.0
"""The CSR graph record's type, `types.SimpleNamespace`, resolved once per
process and held in one shared slot.

Two readers: the graph doors' PACK of a CSR result
(bindings/neighbors_graph_native_door.mojo `csr_graph_record`, lane
sc-kernels-fix-1) and the graph lifecycle's exact-type admission of that
record as an adjacency (providers/python/family_public_lifecycle_pyapi_door.mojo
`_graph_duck_shape`, history-audit-6). The struct and slot moved here from the
graph door unchanged (same slot name, same layout), so both binaries that
compile a reader hold the one slot.

Module state: `GRAPH_RECORD_TYPE` only, a SharedSlot (one process-wide value
whichever binary fills it first); it holds the C type object and is written
identically by every filler.
"""
from std.python import PythonObject
from core.shared_slot import SharedSlot
from bindings.py_balanced import py_call


struct GraphRecordType(Defaultable, Movable):
    # The C type `types.SimpleNamespace` only: no model, state or user data. Resolved once per process and held
    # strongly, so the object is the one resolved.
    var ready: Bool
    var record: PythonObject

    def __init__(out self):
        self.ready = False
        self.record = PythonObject(None)


comptime GRAPH_RECORD_TYPE = SharedSlot[GraphRecordType, "MojolearnGraphRecordTypeV1"]


def graph_record_type_admitted(b: PythonObject) raises -> PythonObject:
    """`types.SimpleNamespace` through the caller's admitted builtins `b`: one
    slot fetch and one flag test per call. `ready` is set last, so a resolve
    that raised is run again whole by the next call."""
    var slot = GRAPH_RECORD_TYPE.get_or_create_ptr()
    if not slot[].ready:
        var types = py_call(b.__import__, PythonObject("types"))
        slot[].record = py_call(b.getattr, types, PythonObject("SimpleNamespace"))
        slot[].ready = True
    return slot[].record
