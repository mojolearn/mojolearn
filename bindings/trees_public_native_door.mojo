# SPDX-License-Identifier: Apache-2.0
# The tree-ensemble owner's operations (`classical_native_call` operations
# `trees_*`, connected by python/mojolearn/_native_trees_bridge.py). Each
# public method of a connected tree class is one call here.
from std.python import Python, PythonObject
from bindings.py_balanced import py_get
from bindings.classical_pandas_door import classical_admit_value
from bindings.msel_fixed_owner_unpack import fixed_owner_context, fixed_owner_fields
from bindings.msel_fixed_owner_pack import fixed_owner_set_params
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.py_trees_resident import trees_resident_stats
from bindings.trees_public_forest_door import forest_get_params, forest_refresh
from providers.python.member_tree_boundary_door import tree_public_fit, tree_args_predict, tree_args_score
from bindings.trees_constructor_native_pack import forest_construct
from bindings.trees_boost_constructor_native_pack import dart_construct
from bindings.trees_public_lifecycle_native_door import forest_public_operation
from providers.python.member_isolation_forest_boundary_door import iforest_operation
from bindings.iforest_public_lifecycle_pack import iforest_public_operation
from providers.python.member_isolation_forest_boundary_door import iforest_getstate
from bindings.trees_public_auxiliary_door import tree_export_state
from bindings.trees_gbdt_adapter_lifecycle_door import gbdt_adapter_public_operation, gbdt_model_public_operation
from bindings.trees_gbdt_parameters_pack import gbdt_adapter_construct, gbdt_adapter_set_params
from bindings.trees_gbdt_parameter_names_unpack import gbdt_init_arguments
from bindings.trees_public_mixin_score_unpack import gbdt_adapter_score
from bindings.trees_explainer_native_door import trees_explainer_operation
from bindings.trees_public_gbdt_fit_door import (
    gbdt_fit, catboost_auto_learning_rate_op, gbdt_inspect, gbdt_initialize, adapter_classifier_fit,
    adapter_regressor_fit, gbdt_ordered_construct, gbdt_feature_freq_construct, adapter_numeric_mode_used,
)
from bindings.trees_public_gbdt_door import gbdt_tree_metadata_op, ordered_rmse_fit, feature_freq_fit
from providers.python.member_gbdt_public_door import (
    gbdt_predict, gbdt_predict_classes, adapter_decision_function, adapter_predict, adapter_predict_proba,
)
from bindings.trees_keys_unpack import trees_keys
from bindings.trees_route_boundary_door import trees_route_context, trees_route_vendor
from bindings.native_operation_codes import OP_LEAF_NONE
from bindings.operation_names_trees import (
    TREES_OPN_TREES_RESIDENT_STATS, TREES_OPN_TREES_GBDT_ADAPTER_CONSTRUCT, TREES_OPN_TREES_GBDT_ADAPTER_PUBLIC_SET_PARAMS,
    TREES_OPN_TREES_IFOREST_GETSTATE, TREES_OPN_TREES_FOREST_GETSTATE, TREES_OPN_TREES_GBDT_GETSTATE,
    TREES_OPN_TREES_FOREST_CONSTRUCT, TREES_OPN_TREES_DART_CONSTRUCT, TREES_OPN_TREES_GBDT_ADAPTER_SET_PARAMS,
    TREES_OPN_TREES_FOREST_GET_PARAMS, TREES_OPN_TREES_FOREST_INITIALIZE, TREES_OPN_TREES_FOREST_FIT,
    TREES_OPN_TREES_FOREST_PREDICT, TREES_OPN_TREES_FOREST_PREDICT_PROBA, TREES_OPN_TREES_SCORE_FOREST,
    TREES_OPN_TREES_BAGGING_MEMBERS, TREES_OPN_TREES_BAGGING_MEMBERS_SET, TREES_OPN_TREES_BOOST_SCORE,
    TREES_OPN_TREES_GBDT_ADAPTER_SCORE, TREES_OPN_TREES_GBDT_INIT, TREES_OPN_TREES_GBDT_ORDERED_INIT,
    TREES_OPN_TREES_GBDT_FEATURE_FREQ_INIT, TREES_OPN_TREES_GBDT_ADAPTER_CLASSIFIER_FIT,
    TREES_OPN_TREES_GBDT_ADAPTER_REGRESSOR_FIT, TREES_OPN_TREES_GBDT_FIT, TREES_OPN_TREES_GBDT_PARAMS,
    TREES_OPN_TREES_GBDT_LEARNING_RATE, TREES_OPN_TREES_GBDT_BOOSTING_TYPE, TREES_OPN_TREES_GBDT_AUTO_LR,
    TREES_OPN_TREES_GBDT_PREDICT, TREES_OPN_TREES_GBDT_PREDICT_CLASSES, TREES_OPN_TREES_GBDT_LEAF_COUNTS,
    TREES_OPN_TREES_GBDT_LEAF_VALUES, TREES_OPN_TREES_GBDT_ORDERED_FIT, TREES_OPN_TREES_GBDT_FEATURE_FREQ_FIT,
    TREES_OPN_TREES_GBDT_ADAPTER_DECISION, TREES_OPN_TREES_GBDT_ADAPTER_PREDICT, TREES_OPN_TREES_GBDT_ADAPTER_PROBA,
    TREES_FIRST_LATE, TREES_END_PUBLIC_IFOREST, TREES_END_PUBLIC_FOREST, TREES_END_PUBLIC_GBDT_ADAPTER,
    TREES_END_PUBLIC_GBDT_MODEL, TREES_END_PUBLIC_META, TREES_END_EXPLAINER, TREES_FIRST_IFOREST, TREES_END_IFOREST,
    TREES_FIRST_PUBLIC_BOOST, TREES_END_PUBLIC_BOOST, TREES_FIRST_BOOST, TREES_END_BOOST, TREES_FIRST_GBDT,
    TREES_END_GBDT, TREES_FIRST_META, TREES_END_META, TREES_OPN_TREES_EXPLAINER_INIT,
    TREES_OPN_TREES_GBDT_FEATURE_IMPORTANCES, TREES_FIRST_IMPORT, TREES_END_IMPORT, TREES_OPN_TREES_EXPLAINER_INTERACTIONS,
)
from bindings.trees_import_door import trees_import_operation
from bindings.gbdt_importances_pack import gbdt_importances_read
from bindings.py_balanced import py_fields as _imp_fields


def trees_public_operation(model: PythonObject, operation: Int, name: String, args: PythonObject,
                           var context: PythonObject) raises -> PythonObject:
    """One `trees_*` operation by its leaf code
    (bindings/operation_names_trees.mojo; lane bw3-trees: the 47 String
    tests of the former name chain are integer compares, in the same order).
    `name` is the operation table's own String, borrowed: the sub-owners that
    still dispatch on the name (iforest, boost, forest/gbdt/meta lifecycles,
    explainer, agnostic) receive it unchanged. OP_LEAF_NONE is a `trees_*`
    name the table does not hold: the old prefix route, for its owner's error
    text only."""
    if py_unavailable(context):
        raise Error("ImportError: mojolearn: the tree ensembles are not connected")
    # A constructor stores the device (checked there) and drops the route:
    # it runs in the connection context, before any route is read.
    if operation == TREES_OPN_TREES_FOREST_CONSTRUCT:
        classical_connect_numpy(context)
        return forest_construct(model, args, context)
    if operation == TREES_OPN_TREES_DART_CONSTRUCT:
        classical_connect_numpy(context)
        return dart_construct(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_CONSTRUCT:
        classical_connect_numpy(context)
        return gbdt_adapter_construct(model, args, context)
    if (operation == TREES_OPN_TREES_GBDT_INIT or operation == TREES_OPN_TREES_GBDT_ORDERED_INIT
            or operation == TREES_OPN_TREES_GBDT_FEATURE_FREQ_INIT):
        # The three gradient-boosting constructors, as the two above. A
        # fixed-owner context (never handed to a constructor today) keeps the
        # late route below, with its field admission.
        var held = trees_keys()
        if py_get(context, held[].k_cv_fixed_owner) is None:
            classical_connect_numpy(context)
            return _gbdt_operation(model, operation, name, args, context)
    # The estimator's route (bindings/trees_route_boundary_door.mojo): the
    # context this operation runs in names the device table set or the CPU
    # table set. One record read; no operation reads the device.
    if operation == TREES_OPN_TREES_EXPLAINER_INIT:
        # TreeExplainer takes no device of its own: it prepares its SHAP
        # state in (and later computes with the entries of) the table set
        # its MODEL runs on, the wrapped model's run context. An argument
        # that is no estimator keeps the connection context and is refused
        # by the explainer's own admission.
        context = trees_route_context(args[0] if len(args) > 0 else model, context)
    else:
        context = trees_route_context(model, context)
    # Connect a loaded NumPy's native types (ndarray inputs, pandas
    # storage); outputs stay mojolearn Arrays.
    classical_connect_numpy(context)
    if operation == OP_LEAF_NONE:
        return _trees_prefixed(model, name, args, context)
    if operation == TREES_OPN_TREES_RESIDENT_STATS:
        # (snapshots kept, bytes kept, uploads so far): tools/ checks only.
        return trees_resident_stats()
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_PUBLIC_SET_PARAMS:
        return gbdt_adapter_set_params(model, args[0], context)
    if operation == TREES_OPN_TREES_IFOREST_GETSTATE:
        # Lane fix-iforest-save-device-forest: a fitted IsolationForest
        # pickles its forest, not the (possibly borrowed) training matrix.
        return iforest_getstate(model, context)
    if operation == TREES_OPN_TREES_FOREST_GETSTATE or operation == TREES_OPN_TREES_GBDT_GETSTATE:
        return tree_export_state(model, operation == TREES_OPN_TREES_FOREST_GETSTATE)
    if operation < TREES_FIRST_LATE:
        # The public lifecycles and the explainers (groups in chain order).
        if operation < TREES_END_PUBLIC_IFOREST:
            return iforest_public_operation(model, name, args, context)
        if operation < TREES_END_PUBLIC_FOREST:
            return forest_public_operation(model, operation, name, args, context)
        if operation < TREES_END_PUBLIC_GBDT_ADAPTER:
            return gbdt_adapter_public_operation(model, name, args, context)
        if operation < TREES_END_PUBLIC_GBDT_MODEL:
            return gbdt_model_public_operation(model, name, args, context)
        # Lane host-split-1 (2026-11-28): the public meta lifecycle
        # (Voting*, Stacking*, MultiOutput*, OneVsRest, CalibratedClassifierCV)
        # and the model-agnostic explainers hold members of any family; their
        # leaves are served by bindings/trees_composition_native_door.mojo in
        # the composition host (the classical door forwards them there:
        # bindings/classical_door_routes.mojo). One reaching this door is refused.
        if operation >= TREES_END_PUBLIC_GBDT_MODEL and operation < TREES_END_PUBLIC_META:
            raise Error("unknown tree ensemble operation " + name)
        if operation < TREES_END_EXPLAINER:
            return trees_explainer_operation(model, operation, args, context)
        raise Error("unknown tree ensemble operation " + name)
    var nk = trees_keys()
    if py_get(context, nk[].k_cv_fixed_owner) is not None:
        context = fixed_owner_context(context)
        _ = fixed_owner_fields(model, context)
        classical_admit_value(args, context)
        if operation == TREES_OPN_TREES_GBDT_ADAPTER_SET_PARAMS:
            return fixed_owner_set_params(model, args[0], context)
    if operation == TREES_OPN_TREES_FOREST_GET_PARAMS:
        return forest_get_params(model, context)
    if operation == TREES_OPN_TREES_FOREST_INITIALIZE:
        _ = forest_refresh(model, String(args[0]), context)
        return PythonObject(None)
    if operation == TREES_OPN_TREES_FOREST_FIT:
        return tree_public_fit(model, args, context)
    if operation == TREES_OPN_TREES_FOREST_PREDICT:
        return tree_args_predict(model, args[0], False, False, context)
    if operation == TREES_OPN_TREES_FOREST_PREDICT_PROBA:
        return tree_args_predict(model, args[0], True, False, context)
    if operation == TREES_OPN_TREES_SCORE_FOREST:
        return tree_args_score(model, args, context)
    if operation >= TREES_FIRST_IFOREST and operation < TREES_END_IFOREST:
        return iforest_operation(model, name, args, context)
    # Lane host-split-1 (2026-11-28): the bagging members, the public boost
    # lifecycle, the boost score, the boost operations (Bagging*, AdaBoost*,
    # DART*, RandomTreesEmbedding: one owner file) and the meta operations
    # are served by bindings/trees_composition_native_door.mojo in the
    # composition host. Their leaves fall through to the refusal below.
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_SCORE:
        return gbdt_adapter_score(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_FEATURE_IMPORTANCES:
        # lane mf-imp6: the stored importances (fresh float64), or NotFittedError
        return gbdt_importances_read(model, _imp_fields(model), context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_SET_PARAMS or (operation >= TREES_FIRST_GBDT and operation < TREES_END_GBDT):
        # `trees_gbdt_adapter_set_params` without a fixed owner reached the
        # GBDT chain by its prefix and was refused there.
        return _gbdt_operation(model, operation, name, args, context)
    if operation >= TREES_FIRST_IMPORT and operation < TREES_END_IMPORT:
        # lane gbdt-import-1: ImportedTreeModel, tested after every older
        # operation (its codes follow all of theirs).
        return trees_import_operation(model, operation, args, context)
    if operation == TREES_OPN_TREES_EXPLAINER_INTERACTIONS:
        # lane shap-interact-1: TreeExplainer.shap_interaction_values, tested
        # after every older code (no older operation pays this compare).
        return trees_explainer_operation(model, operation, args, context)
    raise Error("unknown tree ensemble operation " + name)


def _trees_prefixed(model: PythonObject, operation: String, args: PythonObject,
                    var context: PythonObject) raises -> PythonObject:
    """A `trees_*` name the operation table does not hold: the prefix tests
    of the former chain, in its order (every exact name is in the table), so
    the owner a prefix reaches raises its own unknown-operation text."""
    if operation == "trees_device_vendor_used":
        # `vendor_used()` of an estimator that takes `device=`: asked of the
        # table set its operations run on (never on a fit or predict path).
        return trees_route_vendor(context)
    if operation == "trees_gbdt_adapter_numeric_mode_used":
        # `numeric_mode_used()` of a GBDT adapter (lane smoke-fix-attrs): the
        # tier of the gbdt image of its run context. A name outside the
        # operation table, as the vendor read-back: no table operation pays
        # this compare.
        return adapter_numeric_mode_used(model, context)
    if operation.startswith("trees_public_iforest_"):
        return iforest_public_operation(model, operation, args, context)
    if operation.startswith("trees_public_forest_"):
        return forest_public_operation(model, OP_LEAF_NONE, operation, args, context)
    if operation.startswith("trees_public_gbdt_adapter_"):
        return gbdt_adapter_public_operation(model, operation, args, context)
    if operation.startswith("trees_public_gbdt_model_"):
        return gbdt_model_public_operation(model, operation, args, context)
    # Lane host-split-1: the `trees_public_meta_`, `trees_agnostic_`,
    # `trees_public_boost_`, `trees_boost_` and `trees_meta_` prefixes are the
    # composition door's (bindings/trees_composition_native_door.mojo
    # `_composition_prefixed`); the classical door forwards them there.
    if operation.startswith("trees_explainer_"):
        return trees_explainer_operation(model, OP_LEAF_NONE, args, context)
    var nk = trees_keys()
    if py_get(context, nk[].k_cv_fixed_owner) is not None:
        context = fixed_owner_context(context)
        _ = fixed_owner_fields(model, context)
        classical_admit_value(args, context)
    if operation.startswith("trees_iforest_"):
        return iforest_operation(model, operation, args, context)
    if operation.startswith("trees_gbdt_"):
        raise Error("unknown gradient boosting operation " + operation)
    raise Error("unknown tree ensemble operation " + operation)


def _gbdt_operation(model: PythonObject, operation: Int, name: String, args: PythonObject,
                    context: PythonObject) raises -> PythonObject:
    """GradientBoosting, OrderedRMSE, ExperimentalTwoLevelFeatureFreq and
    the scikit-learn GBDT adapters (bindings/trees_public_gbdt.mojo), by
    leaf code; `name` is for the unknown-operation text only."""
    if operation == TREES_OPN_TREES_GBDT_INIT:
        # CatBoost / XGBoost / LightGBM names resolve to canonical ones before
        # the constructor reads its arguments (lane api-boost).
        return gbdt_initialize(model, gbdt_init_arguments(args, context), context)
    if operation == TREES_OPN_TREES_GBDT_ORDERED_INIT:
        return gbdt_ordered_construct(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_FEATURE_FREQ_INIT:
        return gbdt_feature_freq_construct(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_CLASSIFIER_FIT:
        return adapter_classifier_fit(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_REGRESSOR_FIT:
        return adapter_regressor_fit(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_FIT:
        return gbdt_fit(model, args, context)
    if (operation == TREES_OPN_TREES_GBDT_PARAMS or operation == TREES_OPN_TREES_GBDT_LEARNING_RATE
            or operation == TREES_OPN_TREES_GBDT_BOOSTING_TYPE):
        return gbdt_inspect(model, operation, args, context)
    if operation == TREES_OPN_TREES_GBDT_AUTO_LR:
        return catboost_auto_learning_rate_op(args, context)
    if operation == TREES_OPN_TREES_GBDT_PREDICT:
        return gbdt_predict(model, args[0], context)
    if operation == TREES_OPN_TREES_GBDT_PREDICT_CLASSES:
        return gbdt_predict_classes(model, args[0], context)
    if operation == TREES_OPN_TREES_GBDT_LEAF_COUNTS:
        return gbdt_tree_metadata_op(model, "counts", context)
    if operation == TREES_OPN_TREES_GBDT_LEAF_VALUES:
        return gbdt_tree_metadata_op(model, "values", context)
    if operation == TREES_OPN_TREES_GBDT_ORDERED_FIT:
        return ordered_rmse_fit(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_FEATURE_FREQ_FIT:
        return feature_freq_fit(model, args, context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_DECISION:
        return adapter_decision_function(model, args[0], context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_PREDICT:
        return adapter_predict(model, args[0], context)
    if operation == TREES_OPN_TREES_GBDT_ADAPTER_PROBA:
        return adapter_predict_proba(model, args[0], context)
    raise Error("unknown gradient boosting operation " + name)


def py_unavailable(context: PythonObject) raises -> Bool:
    from bindings.py_balanced import py_contains
    var nk = trees_keys()
    return py_contains(context, nk[].k_trees_unavailable)
