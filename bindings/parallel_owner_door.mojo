# SPDX-License-Identifier: Apache-2.0
# The plain owner of a cooperative multi-GPU driver, by a STATIC call of its family's dispatcher (moved unchanged
# from bindings/classical_parallel_door.mojo `_family_par_owner` and `_family_par_run` by lane MG, 2026-12-04, so
# the public parallel door (bindings/parallel_public_native_door.mojo) and `family_par_run` call the one body; the
# public door could not import classical_parallel_door, which imports it). The four family dispatchers are
# imported here, as they were there; both importers compile into the shared parallel host
# (bindings/_mojolearn_runtime_parallel_host.mojo), which already compiled every family for the driver.
from std.python import PythonObject
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.family_native_door import family_operation_routed
from bindings.classical_cluster_door import family_cluster_operation_routed
from bindings.classical_metrics_door import family_metrics_operation_routed
from bindings.classical_linalg_door import family_linalg_operation_routed
from bindings.native_operation_codes import (
    OP_LEAF_NONE, family_route, family_route_door,
    OP_DOOR_FAMILY, OP_DOOR_CLUSTER, OP_DOOR_METRICS, OP_DOOR_LINALG, OP_DOOR_PARALLEL,
)


def family_par_owner(model: PythonObject, door: Int, route: Int, leaf: Int, operation: String,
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


def family_par_named_owner(model: PythonObject, owner: PythonObject, owner_args: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    """The owner operation `owner` (the caller's own str) of a driver whose owner entry is None: its route word
    and leaf code are one lookup of the str in the operation table (bw2-core); a name the table does not hold
    keeps the prefix chain."""
    var table = operation_lookup()
    var code = operation_code(table, owner)
    if code >= 0:
        return family_par_owner(model, table[].table.doors[code], table[].table.family_routes[code],
                                table[].table.leaves[code], table[].table.names[code], owner_args, context)
    var name = String(owner)
    var word = family_route(name)
    return family_par_owner(model, family_route_door(word), word, OP_LEAF_NONE, name, owner_args, context)
