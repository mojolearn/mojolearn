# SPDX-License-Identifier: Apache-2.0
# Public RF/ET/DT validation, fitted state and output boundary. CV's existing
# trees_forest_* operations remain internal Array operations; public methods
# use this envelope instead of the Python _mode/_sk_validate decorators.
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains, py_fields
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_check_layout
from bindings.classical_arrays_door import classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_validate_unpack import classical_check_y, classical_estimator_name
from bindings.classical_validate_run import classical_check_width
from bindings.admitted_input_unpack import admit_x_unrecorded
from bindings.admitted_input_run import admitted_finite_entry_refuse
from bindings.classical_labels_door import labels_shape_of, _flatten_labels
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.classifier_public_lifecycle_door import classifier_after_fit, _feature_names
from bindings.prep_lda_admission_door import lda_native_labels
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside as _outside, estimator_feature_check as _feature_check
from bindings.sequential_inputs_door import sequential_input
from bindings.trees_public_forest_door import forest_kind, forest_get_params
from bindings.trees_public_forest_door import (
    forest_refresh, forest_validate_stored, forest_capture_mode, forest_effective_mode, forest_prediction_engine,
    forest_ordered_resident_auto,
)
from providers.python.member_tree_boundary_door import tree_public_fit, tree_public_predict, tree_public_score
from bindings.trees_public_auxiliary_door import forest_auxiliary, forest_shape
from bindings.trees_public_state_pack import forest_restore_state, tree_is_fitted
from bindings.trees_side_records_unpack import trees_admit_parameters, trees_finite_mark, trees_finite_clear
from bindings.trees_keys_unpack import trees_keys
from bindings.native_operation_codes import OP_LEAF_NONE
from bindings.operation_names_trees import (
    TREES_OPN_TREES_PUBLIC_FOREST_APPLY, TREES_OPN_TREES_PUBLIC_FOREST_CAPTURE_MODE, TREES_OPN_TREES_PUBLIC_FOREST_DEPTH, TREES_OPN_TREES_PUBLIC_FOREST_EFFECTIVE_MODE, TREES_OPN_TREES_PUBLIC_FOREST_FIT, TREES_OPN_TREES_PUBLIC_FOREST_IS_FITTED, TREES_OPN_TREES_PUBLIC_FOREST_N_LEAVES, TREES_OPN_TREES_PUBLIC_FOREST_ORDERED_RESIDENT_AUTO, TREES_OPN_TREES_PUBLIC_FOREST_PREDICT, TREES_OPN_TREES_PUBLIC_FOREST_PREDICTION_ENGINE, TREES_OPN_TREES_PUBLIC_FOREST_PREDICT_WITH_LEAVES, TREES_OPN_TREES_PUBLIC_FOREST_PROBA, TREES_OPN_TREES_PUBLIC_FOREST_REFRESH, TREES_OPN_TREES_PUBLIC_FOREST_SCORE, TREES_OPN_TREES_PUBLIC_FOREST_SETSTATE, TREES_OPN_TREES_PUBLIC_FOREST_SET_PARAMS, TREES_OPN_TREES_PUBLIC_FOREST_STAGED_PREDICT, TREES_OPN_TREES_PUBLIC_FOREST_VALIDATE_PARAMS,
)
from bindings.py_balanced import py_item
from bindings.trees_route_boundary_door import trees_device_admit
from providers.python.device_route_boundary_door import device_route_clear
from bindings.member_held_view_door import member_records_drop


def _set_params(model: PythonObject, values: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    if py_type(values) is not b.dict:
        raise Error("TypeError: native forest parameter updates require an ordinary dictionary")
    if len(values) == 0:
        return model
    var params = forest_get_params(model, context)
    var names = py_call(b.list, values)
    var unknown = Python.list()
    for i in range(len(names)):  # driver-loop: parameter names before user-value storage
        if py_type(names[i]) is not b.str:
            raise Error("TypeError: native forest parameter names must be exact strings")
        if not py_contains(params, names[i]):
            py_call(unknown.append, names[i])
    if len(unknown):
        raise Error("Invalid parameter(s) " + String(py_call(b.repr, py_call(b.sorted, unknown))) + " for " + classical_estimator_name(model))
    var nk = trees_keys()
    # `device` is checked where it is given, before any field changes.
    trees_device_admit(py_get(values, nk[].k_device), context)
    py_call(params.update, values)
    var fields = py_fields(model)
    # Like reconstruction through the constructor, value checks stay at fit
    # and all prior fitted/cache state is removed only after binding succeeds.
    py_call(fields.clear)
    py_call(fields.update, params)
    py_setitem(fields, nk[].k__has_constructor_parameters, PythonObject(True))
    # The next operation reads the device and resolves the route again.
    device_route_clear(model)
    # The fitted state the fields no longer name goes now (audit w7 R1-TREE; `member_records_drop`, as every
    # full-reset family's set_params): the held forest state (its host blocks and its predict snapshot) was kept
    # until the next fit or the model's death, where the door's cleared fields freed the model arrays here.
    member_records_drop(model)
    return model


def forest_public_operation(model: PythonObject, operation: Int, opname: String, args: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    """One `trees_public_forest_*` method by its leaf code
    (bindings/operation_names_trees.mojo; lane bw3-trees: 18 String tests ->
    integer compares). `opname` is the table's String, borrowed: the shape
    owner takes it and the unknown-operation text prints it. OP_LEAF_NONE is
    a name the table does not hold: it takes the same steps and raises the
    same text as before."""
    classical_check_layout(model, context)
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_SETSTATE:
        var restored = forest_restore_state(model, args[0], context)
        # A restored state carries its own `device`: resolve again.
        device_route_clear(model)
        return restored
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_IS_FITTED:
        return tree_is_fitted(model, True)
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_DEPTH or operation == TREES_OPN_TREES_PUBLIC_FOREST_N_LEAVES:
        return forest_shape(model, opname, context)
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_SET_PARAMS:
        return _set_params(model, args[0], context)
    # The ForestProtocol parameter and mode methods, one call each (lane
    # py-trees, 2026-11-14: their Python bodies moved here). None of them
    # admits X or touches fitted state beyond what the method did.
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_REFRESH:
        _ = forest_refresh(model, forest_kind(model, context), context)
        return PythonObject(None)
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_VALIDATE_PARAMS:
        forest_validate_stored(model, context)
        return PythonObject(None)
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_CAPTURE_MODE:
        _ = forest_capture_mode(py_fields(model), context)
        return PythonObject(None)
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_EFFECTIVE_MODE:
        return PythonObject(forest_effective_mode(py_fields(model), context))
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_PREDICTION_ENGINE:
        return PythonObject(forest_prediction_engine(py_fields(model), context))
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_ORDERED_RESIDENT_AUTO:
        return PythonObject(forest_ordered_resident_auto(model, py_fields(model), context))
    if operation == TREES_OPN_TREES_PUBLIC_FOREST_APPLY or operation == TREES_OPN_TREES_PUBLIC_FOREST_PREDICT_WITH_LEAVES or operation == TREES_OPN_TREES_PUBLIC_FOREST_STAGED_PREDICT:
        var method = String(opname[byte=String("trees_public_forest_").byte_length():])
        # Retained e087692fd public baseline: these auxiliary APIs return
        # Array/tuple-of-Arrays even externally with NumPy loaded. Preserve
        # that boundary and Float32 means, including regressors.
        return forest_auxiliary(model, method, args, context)
    var b = builtin_types()
    var fields = py_fields(model)
    # Once per configuration, not per call (lane perf-trees-owed): the
    # identity record of the stored constructor arguments lives in the
    # native side table (bindings/trees_side_records.mojo).
    trees_admit_parameters(model, fields, py_type(model)._parameter_names, context)
    var fitting = operation == TREES_OPN_TREES_PUBLIC_FOREST_FIT
    classical_admit_value(args, context)
    var name = classical_estimator_name(model)
    if not fitting:
        var scoring = operation == TREES_OPN_TREES_PUBLIC_FOREST_SCORE or (operation == OP_LEAF_NONE and opname.endswith("score"))
        classical_require_fitted(model, False, "score" if scoring else "predict", context)
    # `args` (X among them) was admitted just above: the X check reuses that
    # admission instead of walking X again (perf3-nbr-msel-trees).
    # The one admission of X (bindings/admitted_input_unpack.mojo): refused with
    # scikit-learn's wording and borrowed when it already is C-order float32
    # (one parallel finiteness scan, no cast), otherwise one parallel cast;
    # a matrix the running meta-estimator holds is taken as it is
    # (bindings/py_admitted_registry.mojo, consulted by admit_x_unrecorded).
    # Lane a1b (part 2): a fit defers the finite test of a borrowed X to its
    # kernel entry, which tests the words it uploads (the forest fit's
    # device scan, `forest_device_scan`; the CPU column's host scan in
    # trees_public_forest `_finite_or_refuse`): no host pass here. A cast X
    # is tested in its cast pass. Lane a7c: predict, predict_proba and
    # score defer too: the resident engines test the X they upload and the
    # sequential engines take the door's parallel scan, right before them
    # (trees_public_forest `_public_deferred`); every deferred refusal is
    # the one scikit-learn wording (admitted_finite_refuse).
    var admitted = admit_x_unrecorded(args[0], name, context, True, defer_finite=True)
    var x = admitted.array
    var kind = forest_kind(model, context)
    var classifier = kind.endswith("_classifier")
    var result = PythonObject(None)
    var nk = trees_keys()
    if not fitting:
        # The admitted X is the predict's matrix as is (lane A1
        # admit-trees-labels: it was viewed a second time through trees_f32;
        # lane perf-trees-owed, 2026-11-06, had removed the third).
        var matrix = admitted.copy()
        classical_check_width(matrix.cols, Int(py=py_item(fields, nk[].k_n_features_in_)), name)
        _feature_check(model, fields, args[0], context)
        if operation == TREES_OPN_TREES_PUBLIC_FOREST_PREDICT:
            result = tree_public_predict(model, kind, matrix, False, False, context)
        elif operation == TREES_OPN_TREES_PUBLIC_FOREST_PROBA:
            result = tree_public_predict(model, kind, matrix, True, False, context)
        elif operation == TREES_OPN_TREES_PUBLIC_FOREST_SCORE:
            return tree_public_score(model, kind, matrix, args[1], args[2], context)
        else:
            raise Error("unknown native public forest operation " + opname)
        _ = matrix^
        return _public_result(result, operation == TREES_OPN_TREES_PUBLIC_FOREST_PREDICT, context)
    var rows = admitted.rows
    if fitting:
        var y = args[1]
        if classifier:
            lda_native_labels(y, context, True, name)
            var target_shape = labels_shape_of(y, context)
            if len(target_shape) == 0 or target_shape[0] != rows:
                raise Error("Found input variables with inconsistent numbers of samples")
        else:
            y = classical_check_y(y, rows, name, context, True)
        var depth_object = py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))
        if py_type(depth_object) is not b[].t_int:
            raise Error("TypeError: native forest fit depth must be an exact integer")
        var depth = Int(py=depth_object)
        py_setitem(fields, nk[].k__mojolearn_fitting, PythonObject(depth + 1))
        # A cast X was tested in its cast pass: the fit skips its second
        # scan of it (trees_side_records `trees_finite_known`). A borrowed
        # X is the entry's to test (defer_finite above).
        if admitted.finite:
            trees_finite_mark(x)
        # The try/except lives in `_forest_fit_guarded`, which returns the
        # result: no PythonObject is reassigned inside a try (suspected wrong
        # reference drop under Mojo 1.2.0, the modular/modular#7546 family;
        # runtime-fix-save-forest).
        result = _forest_fit_guarded(model, Python.tuple(x, y, args[2], args[3], args[4]), depth,
                                     admitted.finite, name, context)
        _forest_fit_restore(model, depth)
        fields = py_fields(model)
        if classifier:
            classifier_after_fit(fields, args[0], context)
        else:
            var feature_names = _feature_names(args[0], context)
            if feature_names is None:
                py_call(fields.pop, "feature_names_in_", PythonObject(None))
            else:
                py_setitem(fields, nk[].k_feature_names_in_, feature_names)
            py_setitem(fields, nk[].k__mojolearn_fitted, PythonObject(True))
        return result
    raise Error("unknown native public forest operation " + opname)


def _forest_fit_guarded(model: PythonObject, fit_args: PythonObject, depth: Int, finite: Bool, name: String,
                        context: PythonObject) raises -> PythonObject:
    """`tree_public_fit` (every forest class on its forest member, a tree-ID shard included),
    restoring the fitting depth on a refusal. The fit
    entry's own refusal of a deferred non-finite X (TREES_NONFINITE) is
    raised in the one scikit-learn wording (lane a7c)."""
    try:
        return tree_public_fit(model, fit_args, context)
    except error:
        _forest_fit_restore(model, depth)
        if not finite:
            admitted_finite_entry_refuse(error, name)
        raise error^


def _forest_fit_restore(model: PythonObject, depth: Int) raises:
    """The fit's `finally`: the finite record cleared, the fitting depth
    restored."""
    trees_finite_clear()
    var fields = py_fields(model)
    if depth > 0:
        var nk = trees_keys()
        py_setitem(fields, nk[].k__mojolearn_fitting, PythonObject(depth))
    else:
        _ = py_call(fields.pop, "_mojolearn_fitting", PythonObject(None))


def _public_result(result: PythonObject, predict: Bool, context: PythonObject) raises -> PythonObject:
    # predict has one result for every caller (Andrew, 2026-11-22, lane
    # predict-dtype): the kernel's own dtype (float32 for a forest regressor,
    # the label dtype for a classifier) as a NumPy view when NumPy is loaded.
    # The caller test and the float64 widening pass it guarded are gone from
    # predict: the widening was an exact copy into a second buffer twice the
    # size, for the same values. predict_proba keeps the caller test.
    var nk = trees_keys()
    if classical_is_array(result, context) and py_get(context, nk[].k_ndarray) is not None and (predict or _outside()):
        return sequential_input(result, context)
    return result
