# SPDX-License-Identifier: Apache-2.0
# The `trees_*` operations of the estimators that hold a member of ANY family
# (lane host-split-1, 2026-11-28): Voting*, Stacking*, MultiOutput*, OneVsRest
# and CalibratedClassifierCV (the meta owners), Bagging* and AdaBoost* (the
# boost owner, whose one file and operation names DART* and
# RandomTreesEmbedding share), the bagging members, and the KernelExplainer
# and PermutationExplainer. They were branches of `trees_public_operation`
# (bindings/trees_public_native_door.mojo), which put every family's member
# door in the trees host's closure. The branches are here unchanged, with the
# same steps before them in the same order (the connection check, the
# estimator's route, the NumPy connection, the fixed-owner admission), and are
# compiled into `_mojolearn_runtime_composition_host`
# (bindings/classical_composition_door.mojo). The owners they call, and the
# member calls inside those owners, are the same code.
from std.python import Python, PythonObject
from bindings.py_balanced import py_get, py_contains
from bindings.classical_pandas_door import classical_admit_value
from bindings.msel_fixed_owner_unpack import fixed_owner_context, fixed_owner_fields
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.trees_bagging_members_native_pack import bagging_members, bagging_members_set
from bindings.trees_public_boost_door import boost_operation
from providers.python.tree_boost_public_lifecycle_pyapi_pack import tree_boost_public_operation
from bindings.trees_public_meta_door import meta_operation
from bindings.trees_public_meta_lifecycle_pack import meta_public_operation
from bindings.trees_public_mixin_score_pack import boost_score
from bindings.trees_agnostic_native_door import trees_agnostic_operation
from bindings.trees_keys_unpack import trees_keys
from bindings.trees_route_boundary_door import trees_route_context
from bindings.native_operation_codes import OP_LEAF_NONE
from bindings.operation_names_trees import (
    TREES_OPN_TREES_BAGGING_MEMBERS, TREES_OPN_TREES_BAGGING_MEMBERS_SET, TREES_OPN_TREES_BOOST_SCORE,
    TREES_FIRST_LATE, TREES_FIRST_PUBLIC_META, TREES_END_PUBLIC_META, TREES_FIRST_AGNOSTIC, TREES_END_AGNOSTIC,
    TREES_FIRST_PUBLIC_BOOST, TREES_END_PUBLIC_BOOST, TREES_FIRST_BOOST, TREES_END_BOOST,
    TREES_FIRST_META, TREES_END_META,
)


def trees_composition_operation(model: PythonObject, operation: Int, name: String, args: PythonObject,
                                var context: PythonObject) raises -> PythonObject:
    """One composition `trees_*` operation by its leaf code
    (bindings/operation_names_trees.mojo; the leaves
    bindings/classical_door_routes.mojo `classical_composition_trees_leaf`
    names). `name` is the operation table's own String, borrowed: the
    sub-owners that dispatch on the name receive it unchanged. OP_LEAF_NONE
    is a name the table does not hold: the prefix route, for its owner's
    error text only."""
    var held = trees_keys()
    if py_contains(context, held[].k_trees_unavailable):
        raise Error("ImportError: mojolearn: the tree ensembles are not connected")
    # The estimator's route (bindings/trees_route_boundary_door.mojo): the
    # context this operation runs in names the device table set or the CPU
    # table set. One record read; no operation reads the device.
    context = trees_route_context(model, context)
    # Connect a loaded NumPy's native types (ndarray inputs, pandas
    # storage); outputs stay mojolearn Arrays.
    classical_connect_numpy(context)
    if operation == OP_LEAF_NONE:
        return _composition_prefixed(model, name, args, context)
    if operation < TREES_FIRST_LATE:
        # The public meta lifecycle and the model-agnostic explainers.
        if operation >= TREES_FIRST_PUBLIC_META and operation < TREES_END_PUBLIC_META:
            return meta_public_operation(model, name, args, context)
        if operation >= TREES_FIRST_AGNOSTIC and operation < TREES_END_AGNOSTIC:
            return trees_agnostic_operation(model, operation, name, args, context)
        raise Error("unknown tree ensemble operation " + name)
    var nk = trees_keys()
    if py_get(context, nk[].k_cv_fixed_owner) is not None:
        context = fixed_owner_context(context)
        _ = fixed_owner_fields(model, context)
        classical_admit_value(args, context)
    if operation == TREES_OPN_TREES_BAGGING_MEMBERS:
        return bagging_members(model, context)
    if operation == TREES_OPN_TREES_BAGGING_MEMBERS_SET:
        return bagging_members_set(model, args[0], context)
    if operation >= TREES_FIRST_PUBLIC_BOOST and operation < TREES_END_PUBLIC_BOOST:
        return tree_boost_public_operation(model, name, args, context)
    if operation == TREES_OPN_TREES_BOOST_SCORE:
        return boost_score(model, args, context)
    if operation >= TREES_FIRST_BOOST and operation < TREES_END_BOOST:
        return boost_operation(model, name, args, context)
    if operation >= TREES_FIRST_META and operation < TREES_END_META:
        # Voting*, Stacking*, MultiOutput*, OneVsRest, CalibratedClassifierCV
        return meta_operation(model, name, args, context)
    raise Error("unknown tree ensemble operation " + name)


def _composition_prefixed(model: PythonObject, operation: String, args: PythonObject,
                          var context: PythonObject) raises -> PythonObject:
    """A composition `trees_*` name the operation table does not hold: the
    prefix tests of the former chain, in its order (every exact name is in the
    table), so the owner a prefix reaches raises its own unknown-operation
    text."""
    if operation.startswith("trees_public_meta_"):
        return meta_public_operation(model, operation, args, context)
    if operation.startswith("trees_agnostic_"):
        return trees_agnostic_operation(model, OP_LEAF_NONE, operation, args, context)
    var nk = trees_keys()
    if py_get(context, nk[].k_cv_fixed_owner) is not None:
        context = fixed_owner_context(context)
        _ = fixed_owner_fields(model, context)
        classical_admit_value(args, context)
    if operation.startswith("trees_public_boost_"):
        return tree_boost_public_operation(model, operation, args, context)
    if operation.startswith("trees_boost_"):
        return boost_operation(model, operation, args, context)
    if operation.startswith("trees_meta_"):
        return meta_operation(model, operation, args, context)
    raise Error("unknown tree ensemble operation " + operation)
