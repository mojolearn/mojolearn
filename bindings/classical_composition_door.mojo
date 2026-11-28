# SPDX-License-Identifier: Apache-2.0
# The composition operations of `classical_native_call`, as their own compiled
# door (lane host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md section 8).
# These are the operations of the estimators that hold a member of ANY family
# (Voting*, Stacking*, MultiOutput*, OneVsRest, CalibratedClassifierCV,
# Bagging*, AdaBoost*, the KernelExplainer and PermutationExplainer; DART* and
# RandomTreesEmbedding share the boost owner's file) and of the archive
# readers that restore any estimator. They were operations of the tree door
# (bindings/classical_trees_door.mojo), so `_mojolearn_runtime_trees_host`
# compiled every family's member door. bindings/classical_native_pack.mojo
# forwards them here with the caller's own argument tuple (PyObject_Call of
# `context["classical_composition_door"]`, no Python frame), exactly as it
# forwards the tree and family operations: the steps, their order, the
# contexts they read and the error mapping are the ones the tree door ran
# before, moved unchanged. Which operation is one of them:
# bindings/classical_door_routes.mojo. How a member is called does not change:
# the owners below call their members through the same compiled member doors.
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.host_archive_native_door import host_archive_build, host_archive_format
from bindings.host_archive_predict_native_pack import host_archive_predict
from bindings.native_operation_codes import operation_table, OP_LEAF_NONE, OP_DOOR_NONE, OP_DOOR_COMPOSITION
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.trees_composition_native_door import trees_composition_operation
from bindings.py_balanced import py_type, py_get
from bindings.admitted_call_door import AdmittedCall
from bindings.classical_door_routes import classical_composition_operation, classical_composition_classical_leaf
from bindings.classical_keys_unpack import classical_keys
from bindings.operation_names_classical import (
    CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL, CLASSICAL_OPN_HOST_ARCHIVE_LOAD, CLASSICAL_OPN_HOST_ARCHIVE_MODEL,
    CLASSICAL_OPN_HOST_ARCHIVE_PREDICT, CLASSICAL_OPN_HOST_ARCHIVE_PREDICT_PROBA, CLASSICAL_OPN_HOST_ARCHIVE_FORMAT,
)
from providers.python.device_route_boundary_door import archive_load_device


def _composition_coded(model: PythonObject, code: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A composition `trees_*` operation by its integer code: the leaf and
    the name come from the table, as the tree door's coded path read them."""
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    # The table's `doors` word, resolved once per process at table fill
    # (bindings/native_operation_codes.mojo; lane composition-state-1): the
    # word the classical door forwarded on. One read and one compare, where
    # the route compare and the leaf range tests ran per call. Only a
    # `trees_*` composition leaf holds OP_DOOR_COMPOSITION, so a code of any
    # other door, or of the archive readers (string operations only,
    # OP_DOOR_NONE), is refused as before.
    if table[].doors[code] != OP_DOOR_COMPOSITION:
        raise Error("TypeError: native operation code is not a composition operation")
    return trees_composition_operation(model, table[].leaves[code], table[].names[code], args, context)


def _composition_leaf(model: PythonObject, operation: Int, name: String, args: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """The archive readers by their leaf (bindings/operation_names_classical.mojo):
    the branches of the tree door's `_trees_leaf`, unchanged."""
    var nk = classical_keys()
    if operation == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT or operation == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT_PROBA:
        var predict_context = py_get(context, nk[].k_host_archive_predict_context)
        if predict_context is None:
            raise Error("RuntimeError: native host archive schemas are not connected")
        return host_archive_predict(args[0], args[1], operation == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT_PROBA, predict_context)
    if (operation == CLASSICAL_OPN_HOST_ARCHIVE_MODEL or operation == CLASSICAL_OPN_HOST_ARCHIVE_LOAD
            or operation == CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL):
        var archive_context = py_get(context, nk[].k_host_archive_context)
        if archive_context is None:
            raise Error("RuntimeError: native host archive schemas are not connected")
        # Checkpoint input admission belongs to the archive reader: its
        # exact native file descriptors and standard path layouts include
        # BytesIO/FileIO/buffered streams, which numeric-array admission
        # correctly refuses for unrelated estimator operations.
        var loaded = host_archive_build(args[0], archive_context, model if operation == CLASSICAL_OPN_HOST_ARCHIVE_LOAD else PythonObject(None), operation == CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL)
        if operation == CLASSICAL_OPN_HOST_ARCHIVE_LOAD and len(args) > 1:
            archive_load_device(loaded, args[1], context)
        return loaded
    if operation == CLASSICAL_OPN_HOST_ARCHIVE_FORMAT:
        # The saved file's format tag alone (lane host-glue-finish-1): tested after the
        # readers above, so a load or a prediction makes the compares it made before.
        var format_context = py_get(context, nk[].k_host_archive_context)
        if format_context is None:
            raise Error("RuntimeError: native host archive schemas are not connected")
        return host_archive_format(args[0], format_context)
    raise Error("RuntimeError: unknown native tree operation " + name)


def classical_composition_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`composition_native_call(model, operation, args, context)`: the same
    four arguments `classical_native_call` received."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: composition_native_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is b.int and py_type(request[3]) is b.dict:
            var coded = _composition_coded(request[0], Int(py=request[1]), request[2], request[3])
            return coded.steal_data()
        if py_type(request[1]) is not b.str or py_type(request[3]) is not b.dict:
            raise Error("TypeError: native classical operations require an exact operation string and context dictionary")
        # One dictionary lookup of the caller's own str in the operation
        # table, as the tree door makes. Only a name the table does not hold
        # builds its String.
        var names = operation_lookup()
        var code = operation_code(names, request[1])
        if code >= 0:
            # The same stored word the classical door forwarded on (lane
            # composition-state-1): one read and one compare for a `trees_*`
            # composition operation, no route compare and no leaf range test.
            var door = names[].table.doors[code]
            if door == OP_DOOR_COMPOSITION:
                var routed = trees_composition_operation(request[0], names[].table.leaves[code], names[].table.names[code],
                                                         request[2], request[3])
                return routed.steal_data()
            # OP_DOOR_NONE is the classical door's own names (the table's
            # OP_ROUTE_CLASSICAL rows, and only they). The archive readers are
            # five of them; the table holds no door word for them, so their
            # two-compare leaf test stays, for an archive call and a refusal only.
            if door == OP_DOOR_NONE and classical_composition_classical_leaf(names[].table.leaves[code]):
                var leaf = _composition_leaf(request[0], names[].table.leaves[code], names[].table.names[code],
                                             request[2], request[3])
                return leaf.steal_data()
            raise Error("RuntimeError: unknown native tree operation " + String(request[1]))
        var operation = String(request[1])
        if not classical_composition_operation(operation):
            raise Error("RuntimeError: unknown native tree operation " + operation)
        var result = trees_composition_operation(request[0], OP_LEAF_NONE, operation, request[2], request[3])
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
