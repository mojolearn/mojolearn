# SPDX-License-Identifier: Apache-2.0
# The parallel drivers of `classical_native_call` as their own compiled door
# (lane family-host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md section 9):
# `family_par_public` (FR_PAR_PUBLIC, the public parallel boundary,
# bindings/parallel_public_native_door.mojo) and `family_par_run` (FR_PAR_RUN,
# the cooperative multi-GPU driver). They were branches of the one family
# dispatcher (bindings/family_native_door.mojo), compiled into
# `_mojolearn_runtime_family_host`; a driver runs an owner of ANY family, so
# they are registered by the shared parallel host
# (bindings/_mojolearn_runtime_parallel_host.mojo, `family_parallel_native_call`),
# not by a family's host. bindings/classical_native_pack.mojo forwards them
# here with the caller's own argument tuple (PyObject_Call of
# `context["classical_parallel_door"]`, no Python frame); the family admission
# and the error mapping are the ones bindings/classical_family_door.mojo runs.
#
# `family_par_run` and a family owner (owner entry None). The driver called
# the family owner by a static call inside the one dispatcher. The owners are
# now compiled in their families' host bindings, so the driver hands the
# owner's operation to that family's compiled door, the one
# `classical_native_call` would forward it to: `context[<door key>]`, a held
# key, called with (model, owner operation, owner args, context). This is the
# call the driver already makes for an owner with its own compiled entry
# (`family_call(owner_entry, ...)`): one argument tuple and one PyObject_Call
# per driver call, once per driver call and never per row or per device. The
# owner's door repeats the family admission of the model and maps the owner's
# error itself (the same mapping, on the same model and context), and this
# door restores that exception unchanged.
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type, py_get
from bindings.admitted_call_door import AdmittedCall
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from bindings.classical_door_routes import classical_family_operation
from bindings.classical_keys_unpack import classical_keys
from bindings.family_common_pack import family_call
from bindings.parallel_public_native_door import parallel_public_operation
from bindings.parallel_plan_door import plan_devices, plan_enter_all, plan_exit_all
from bindings.parallel_plan_specs import par_spec_families, par_spec_rebuild, par_spec_admits, par_spec_driver_name
from bindings.parallel_keys_unpack import parallel_keys
from bindings.py_keys import py_op_code
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.native_operation_codes import (
    operation_table, OP_ROUTE_FAMILY, family_route, family_route_owner, family_owner_door,
    FAMILY_DOOR_CLUSTER, FAMILY_DOOR_METRICS, FAMILY_DOOR_LINALG, FAMILY_DOOR_PARALLEL,
    FR_PAR_PUBLIC, FR_PAR_RUN)


def _family_par_owner_door(route: Int, operation: PythonObject, context: PythonObject) raises -> PythonObject:
    """The compiled family door that serves the owner with this route word:
    the entry import setup retained in the connection context under the
    door's held key (python/mojolearn/_native_classical_bridge.py
    `_CLASSICAL_DOORS`). Integer compares on the owner word; no table."""
    var door = family_owner_door(family_route_owner(route))
    if door == FAMILY_DOOR_PARALLEL:
        # No driver spec admits a driver as its owner
        # (bindings/parallel_plan_specs.mojo); refused as the dispatcher
        # refused an owner it did not hold.
        raise Error("RuntimeError: unknown family operation " + String(operation))
    var nk = classical_keys()
    var entry = PythonObject(None)
    if door == FAMILY_DOOR_CLUSTER:
        entry = py_get(context, nk[].k_classical_cluster_door)
    elif door == FAMILY_DOOR_METRICS:
        entry = py_get(context, nk[].k_classical_metrics_door)
    elif door == FAMILY_DOOR_LINALG:
        entry = py_get(context, nk[].k_classical_linalg_door)
    else:
        entry = py_get(context, nk[].k_classical_family_door)
    if entry is None:
        raise Error("ImportError: the compiled family door of " + String(operation) + " is not connected; build the complete host layout and start a fresh process")
    # As `classical_door_call` (bindings/classical_native_pack.mojo): import
    # setup stored only a compiled entry under a door key, and the door is
    # not type-checked again per call.
    return entry


def _family_par_run(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A cooperative multi-GPU driver as one native call
    (lane/native-parallel-driver-20261024,
    plan NATIVE_PARALLEL_DRIVER_20261024 (git history)): args (driver, devices,
    owner operation, owner args, owner entry, owner context, plan bindings).
    The driver's shell made its type and mode refusals and resolved the
    plain method's entry, context and bindings. Here: the devices and route
    are admitted as the old pool admitted them, the owner operation must be
    one the driver's spec names (bindings/parallel_plan_specs.mojo), the plan
    binds the devices to this thread in every binding the plain owner
    reaches, for the families the old worker's environment enabled, and the
    plain owner runs: a family operation through its family's compiled door
    (owner entry None), any other through the plain method's own compiled
    entry and context. The plans are released in a `finally`."""
    # bw2-parallel: the driver and its owner operation are one lookup each of
    # the caller's own str in the parallel key table (it built two Strings
    # and walked the specs' name chains per call). Only a refusal builds the
    # names' text.
    var nk = parallel_keys()
    var driver = py_op_code(nk[].ops_par_driver, args[0])
    if not par_spec_admits(driver, py_op_code(nk[].ops_par_owner, args[2])):
        raise Error("RuntimeError: parallel driver " + String(args[0]) + " does not run " + String(args[2]))
    var devices = plan_devices(args[1], String(par_spec_driver_name(driver)), True, context)
    var owner_args = args[3]
    var owner_entry = args[4]
    var owner_context = args[5]
    var bindings = args[6]
    if owner_entry is not None and py_type(owner_entry) is not context["family_builtin_type"]:
        raise Error("TypeError: a parallel driver's owner must be a compiled entry")
    if len(bindings) == 0:
        raise Error("ImportError: " + String(par_spec_rebuild(driver)))
    var result = PythonObject(None)
    plan_enter_all(bindings, devices, String(par_spec_rebuild(driver)), par_spec_families(driver))
    try:
        if owner_entry is None:
            # The owner's route word is one lookup of the driver's own str in
            # the operation table (bw2-core); a name the table does not hold
            # keeps the prefix chain. The owner runs through its family's
            # compiled door (header): never back into this driver, since no
            # driver spec admits `family_par_run` as its owner.
            var table = operation_lookup()
            var code = operation_code(table, args[2])
            var route = 0
            if code >= 0:
                route = table[].table.family_routes[code]
            else:
                route = family_route(String(args[2]))
            var door = _family_par_owner_door(route, args[2], context)
            result = family_call(door, model, args[2], owner_args, context)
        else:
            # The owner name is the caller's own str (it was a str built
            # from the String copy of it).
            result = family_call(owner_entry, model, args[2], owner_args, owner_context)
    finally:
        plan_exit_all(bindings)
    return result


def family_parallel_operation_routed(model: PythonObject, route: Int, operation: String, args: PythonObject,
                                     context: PythonObject) raises -> PythonObject:
    """A parallel driver by its packed route word: FR_PAR_RUN or
    FR_PAR_PUBLIC; any other owner is refused. Neither has an
    estimator-argument step or a cluster flag (their route words are the
    owner alone)."""
    var owner = family_route_owner(route)
    if owner == FR_PAR_RUN:
        return _family_par_run(model, args, context)
    if owner == FR_PAR_PUBLIC:
        return parallel_public_operation(model, args, context)
    raise Error("RuntimeError: unknown family operation " + operation)


def _parallel_coded(model: PythonObject, code: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A `family_par_*` operation by its integer code: the route word and
    the name come from the table, as the classical door's coded path read
    them."""
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    var route = table[].routes[code]
    if route != OP_ROUTE_FAMILY:
        raise Error("TypeError: native operation code is not a family operation")
    _ = classical_family_admit(model)
    return family_parallel_operation_routed(model, table[].family_routes[code], table[].names[code], args, context)


def classical_parallel_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`family_parallel_native_call(model, operation, args, context)`: the
    same four arguments `classical_native_call` received."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: family_parallel_native_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is b.int and py_type(request[3]) is b.dict:
            var coded = _parallel_coded(request[0], Int(py=request[1]), request[2], request[3])
            return coded.steal_data()
        if py_type(request[1]) is not b.str or py_type(request[3]) is not b.dict:
            raise Error("TypeError: native classical operations require an exact operation string and context dictionary")
        var model = request[0]
        # One dictionary lookup of the caller's own str for a table name
        # (bw2-core); only a name the table does not hold builds its String.
        var table = operation_lookup()
        var code = operation_code(table, request[1])
        if code >= 0 and table[].table.routes[code] == OP_ROUTE_FAMILY:
            _ = classical_family_admit(model)
            var routed = family_parallel_operation_routed(model, table[].table.family_routes[code],
                                                          table[].table.names[code], request[2], request[3])
            return routed.steal_data()
        var operation = String(request[1])
        if not classical_family_operation(operation):
            raise Error("RuntimeError: unknown family operation " + operation)
        _ = classical_family_admit(model)
        var family = family_parallel_operation_routed(model, family_route(operation), operation, request[2],
                                                      request[3])
        return family.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
