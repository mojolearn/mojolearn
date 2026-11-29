# SPDX-License-Identifier: Apache-2.0
# The `family_*` operations of the LINALG release family as their own
# compiled door (lane family-host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md
# section 9): Cholesky (FR_CHOL), the packed low-bit weights (FR_LOW, a
# front-end over the linalg provider) and the linalg functions with the
# resampling and parallel-graph functions that share their owner file
# (FR_LINALG_OPS: `family_lin_*`, `family_rs_*`, `family_pg_*`). They were
# branches of the one family dispatcher (bindings/family_native_door.mojo),
# compiled into `_mojolearn_runtime_family_host` beside the cluster, kernel
# and metrics owners; they moved WHOLE: each branch is the text that ran
# there. None of them has an estimator-argument step or the cluster refusal
# (their route words carry neither). bindings/classical_native_pack.mojo
# forwards them here with the caller's own argument tuple (PyObject_Call of
# the door table's "family_linalg_native_call", no Python frame); the family admission
# and the error mapping are the ones bindings/classical_family_door.mojo runs.
# Registered as `family_linalg_native_call` by
# bindings/_mojolearn_runtime_linalg_host.mojo.
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from bindings.classical_door_routes import classical_family_operation
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.linalg_native_door import linalg_operation, linalg_unknown_operation
from bindings.linalg_ops_native_unpack import linalg_ops_operation, linalg_ops_unknown_operation
from providers.python.lowbit_weight_pyapi_door import lowbit_weight_operation, lowbit_weight_unknown_operation
from bindings.pkpd_native_door import pkpd_operation
from bindings.native_operation_codes import (
    operation_table, OP_ROUTE_FAMILY, family_route, family_route_owner, OP_LEAF_NONE,
    FR_CHOL, FR_LOW, FR_LINALG_OPS, FR_PKPD, FR_PMX)
from bindings.linalg_ops_pmx_door import pm_operation


def family_linalg_operation_routed(model: PythonObject, route: Int, leaf: Int, operation: String,
                                   args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A linalg-family `family_*` operation by its packed route word and
    leaf code (bindings/native_operation_codes.mojo `family_routes` and
    `leaves`): owners FR_CHOL, FR_LOW and FR_LINALG_OPS, in the order of the
    former chain; any other owner is refused. Every owner here is converted:
    it takes `leaf`, and `operation` only for its unknown-operation text."""
    var owner = family_route_owner(route)
    if owner == FR_CHOL:
        if leaf == OP_LEAF_NONE:
            linalg_unknown_operation(operation)
        return linalg_operation(model, leaf, args, context)
    if owner == FR_LOW:
        if leaf == OP_LEAF_NONE:
            lowbit_weight_unknown_operation(operation)
        return lowbit_weight_operation(model, leaf, args, context)
    if owner == FR_LINALG_OPS:
        if leaf == OP_LEAF_NONE:
            linalg_ops_unknown_operation(operation)
        return linalg_ops_operation(model, leaf, args, context)
    # lane pk-ode-1: the pharmacometrics functions, tested after the three older owners (they pay nothing)
    if owner == FR_PKPD:
        if leaf == OP_LEAF_NONE:
            raise Error("RuntimeError: unknown pharmacometrics operation " + operation)
        return pkpd_operation(leaf, args, context)
    if owner == FR_PMX:
        # lane nlme-sim-1: tested after every older owner (FR_PKPD included), so no older operation pays this compare
        if leaf == OP_LEAF_NONE:
            raise Error("RuntimeError: unknown pharmacometrics operation " + operation)
        return pm_operation(leaf, args, context)
    raise Error("RuntimeError: unknown family operation " + operation)


def _linalg_coded(model: PythonObject, code: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A `family_*` operation by its integer code: the route word and the
    name come from the table, as the classical door's coded path read them."""
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    var route = table[].routes[code]
    if route != OP_ROUTE_FAMILY:
        raise Error("TypeError: native operation code is not a family operation")
    _ = classical_family_admit(model)
    return family_linalg_operation_routed(model, table[].family_routes[code], table[].leaves[code],
                                          table[].names[code], args, context)


def classical_linalg_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`family_linalg_native_call(model, operation, args, context)`: the same
    four arguments `classical_native_call` received."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: family_linalg_native_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is b.int and py_type(request[3]) is b.dict:
            var coded = _linalg_coded(request[0], Int(py=request[1]), request[2], request[3])
            return coded.steal_data()
        if py_type(request[1]) is not b.str or py_type(request[3]) is not b.dict:
            raise Error("TypeError: native classical operations require an exact operation string and context dictionary")
        var model = request[0]
        # One dictionary lookup of the caller's own str for a table name
        # (bw2-core); only a name the table does not hold builds its String,
        # for the prefix route and the owner's unknown-operation text.
        var table = operation_lookup()
        var code = operation_code(table, request[1])
        if code >= 0 and table[].table.routes[code] == OP_ROUTE_FAMILY:
            _ = classical_family_admit(model)
            var routed = family_linalg_operation_routed(model, table[].table.family_routes[code],
                                                        table[].table.leaves[code], table[].table.names[code],
                                                        request[2], request[3])
            return routed.steal_data()
        var operation = String(request[1])
        if not classical_family_operation(operation):
            raise Error("RuntimeError: unknown family operation " + operation)
        _ = classical_family_admit(model)
        var family = family_linalg_operation_routed(model, family_route(operation), OP_LEAF_NONE, operation,
                                                    request[2], request[3])
        return family.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
