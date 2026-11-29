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
# the door table's "family_parallel_native_call", no Python frame); the family admission
# and the error mapping are the ones bindings/classical_family_door.mojo runs.
#
# `family_par_run` and a family owner (owner entry None). The driver calls
# the family owner by a STATIC call, as it did inside the one dispatcher: the
# four family dispatchers (bindings/family_native_door.mojo,
# classical_cluster_door.mojo, classical_metrics_door.mojo,
# classical_linalg_door.mojo) are imported here and the owner's door word
# (the table's `doors` column) picks one. No crossing, tuple, admission or
# lookup is added to a driver call. This is why the binding that registers
# this door is the shared parallel host: like the composition host, a binding
# that can run an owner of any family compiles every family; the four family
# hosts each still compile their own family only.
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from bindings.classical_door_routes import classical_family_operation
from bindings.family_common_pack import family_call
from bindings.parallel_public_native_door import parallel_public_operation
from bindings.parallel_plan_door import plan_devices, plan_enter_all, plan_exit_all
from bindings.parallel_plan_specs import par_spec_families, par_spec_rebuild, par_spec_admits, par_spec_driver_name
from bindings.parallel_keys_unpack import parallel_keys
from bindings.py_keys import py_op_code
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.family_native_door import family_operation_routed
from bindings.classical_cluster_door import family_cluster_operation_routed
from bindings.classical_metrics_door import family_metrics_operation_routed
from bindings.classical_linalg_door import family_linalg_operation_routed
from bindings.native_operation_codes import (
    operation_table, OP_ROUTE_FAMILY, OP_LEAF_NONE, family_route, family_route_owner, family_route_door,
    OP_DOOR_FAMILY, OP_DOOR_CLUSTER, OP_DOOR_METRICS, OP_DOOR_LINALG, OP_DOOR_PARALLEL,
    FR_PAR_PUBLIC, FR_PAR_RUN)


def _family_par_owner(model: PythonObject, door: Int, route: Int, leaf: Int, operation: String,
                      owner_args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A driver's family owner by a static call of its family's dispatcher,
    picked by the owner's door word (`OP_DOOR_*`): at most four integer
    compares, then the steps `_family_owner_call` ran (the estimator-argument
    step, the cluster refusal, the owner). Non-recursive: no dispatcher here
    reaches a driver."""
    # The kernel family first (lane perf-fix-12a, perf-audit-11 A9): the owner of the drivers at 0f0842675b,
    # which called `_family_owner_call` directly, now pays one compare. Safe to test before the others: the
    # door words are distinct (bindings/native_operation_codes.mojo: OP_DOOR_FAMILY = 1, OP_DOOR_CLUSTER = 3,
    # OP_DOOR_METRICS = 4, OP_DOOR_LINALG = 5, OP_DOOR_PARALLEL = 6), and the fall-through below already sent
    # OP_DOOR_FAMILY to the same call.
    if door == OP_DOOR_FAMILY:
        return family_operation_routed(model, route, leaf, operation, owner_args, context)
    if door == OP_DOOR_CLUSTER:
        return family_cluster_operation_routed(model, route, leaf, operation, owner_args, context)
    if door == OP_DOOR_METRICS:
        return family_metrics_operation_routed(model, route, leaf, operation, owner_args, context)
    if door == OP_DOOR_LINALG:
        return family_linalg_operation_routed(model, route, leaf, operation, owner_args, context)
    if door == OP_DOOR_PARALLEL:
        # No driver spec admits a driver as its owner
        # (bindings/parallel_plan_specs.mojo); refused as the dispatcher
        # refused an owner it did not hold.
        raise Error("RuntimeError: unknown family operation " + operation)
    # The kernel owners, the model-selection and manifold forwards, and an
    # unknown owner (refused there with the same text).
    return family_operation_routed(model, route, leaf, operation, owner_args, context)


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
    plain owner runs: a family operation here (owner entry None), any other
    through the plain method's own compiled entry and context. The plans are released in a `finally`."""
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
            # No recursion back into a driver (lane ne-fix-hang3): the owner
            # runs through `_family_par_owner`, which never reaches this
            # function. Same steps: no driver spec in
            # bindings/parallel_plan_specs.mojo admits `family_par_run` as its
            # owner, so the owner is never the driver itself.
            # bw2-core: the owner's route word and leaf code are one lookup
            # of the driver's own str in the operation table. A name the
            # table does not hold keeps the prefix chain.
            var table = operation_lookup()
            var code = operation_code(table, args[2])
            if code >= 0:
                result = _family_par_owner(model, table[].table.doors[code], table[].table.family_routes[code],
                                           table[].table.leaves[code], table[].table.names[code], owner_args,
                                           context)
            else:
                var owner = String(args[2])
                var word = family_route(owner)
                result = _family_par_owner(model, family_route_door(word), word, OP_LEAF_NONE, owner, owner_args,
                                           context)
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
