# SPDX-License-Identifier: Apache-2.0
# Public GBDT adapter boundary. The compiled tree owners retain training and
# prediction; this envelope replaces _mode's Python validation, fit tracking,
# feature-name checks and output conversion. NaN X remains the learner's policy.
from bindings.native_typed_context_pack import native_typed_context
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.mode_metadata_native_door import _fields
from bindings.params_metadata_native_door import _read, _resolved
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.classical_attributes_door import classical_check_layout
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_validate_unpack import classical_refuse_sparse, classical_check_y, classical_estimator_name
from bindings.classical_validate_run import classical_check_width
from bindings.classical_labels_door import labels_shape_of, _flatten_labels
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.classifier_public_lifecycle_door import classifier_after_fit, classifier_label_list, _feature_names
from bindings.prep_lda_admission_door import lda_native_labels
from bindings.parallel_public_result_door import parallel_public_result
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_feature_check
from bindings.trees_constructor_native_unpack import tree_parameter_storage
from bindings.trees_public_state_unpack import _release_tree_values
from bindings.trees_public_state_pack import tree_is_fitted
from bindings.admitted_input_unpack import admit_f32, classical_view
# TOMBSTONE: trees_view / trees_check_rank / trees_f32_view uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from bindings.native_loaded_module_door import NativeModules
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put, trees_side_drop, trees_key_same, trees_key_fields
from bindings.py_model_records import (
    records_stamped_get, records_stamped_put, records_stampable, records_drop, ContentRecord, content_fields,
    content_object, RECORDS_TREES,
)
from bindings.trees_public_gbdt_fit_door import (
    adapter_classifier_fit, adapter_regressor_fit, _adapter_eval, adapter_new_learner, adapter_validate_params,
)
from bindings.trees_public_gbdt_fit_door import gbdt_fit, _tables as _gbdt_tables, _in as _gbdt_in
from bindings.trees_public_gbdt_fit_door import gbdt_constraint_names_wanted
from bindings.trees_public_gbdt_door import adapter_decision_function, adapter_predict, adapter_predict_proba
from bindings.trees_public_gbdt_door import gbdt_predict, gbdt_predict_proba, ordered_rmse_fit, feature_freq_fit
from bindings.trees_public_mixin_score_unpack import gbdt_adapter_score
from bindings.trees_keys_unpack import trees_keys
from bindings.py_balanced import py_item


def _context(context: PythonObject) raises -> PythonObject:
    # Existing numerical/label checks use isinstance. Concrete native type
    # tuples prevent numbers.Real/Integral ABC hooks from executing in Python.
    # Cached per connected context (bindings/native_typed_context.mojo).
    return native_typed_context(context, False, True)


def _learner_state(learner: PythonObject, context: PythonObject) raises:
    var b = native_loaded_module("builtins")
    var nk = trees_keys()
    var cls = py_item(py_item(context, nk[].k_trees_gbdt_adapter_tables), nk[].k_learner)
    if py_type(learner) is not cls:
        raise Error("TypeError: GBDT adapters require their connected native learner")
    classical_check_layout(learner, py_item(context, nk[].k_trees_state_layouts)[cls])
    var fields = _fields(learner)
    var keys = py_call(b.list, fields)
    tree_parameter_storage(learner, keys)
    for i in range(len(keys)):  # driver-loop: fitted learner metadata before scalar protocols or native calls
        var name = String(keys[i])
        var value = fields[keys[i]]
        if name == "_resident":
            _release_tree_values(Python.list(value), Python.list(), context)
            if value is not None:
                if py_type(value) is not b.tuple or len(value) != 4:
                    raise Error("TypeError: GBDT resident cache must be a native four-item tuple")
                if py_type(value[2]) is not b.str or py_type(value[3]) is not b.int:
                    raise Error("TypeError: GBDT resident cache requires native text and handle metadata")
        else:
            classical_admit_value(value, context)
    var text = py_get(fields, nk[].k_model_)
    if text is not None and py_type(text) is not b.str:
        raise Error("TypeError: GBDT fitted model text must be an exact string")


comptime _STATE_SLOT = "trees_gbdt_adapter_state_v1"
comptime _STATE_STAMP = "trees_gbdt_adapter_state_stamp_v1"


def _state_stamp(model: PythonObject, fields: PythonObject) raises:
    """Stamp the admitted adapter state with the adapter's generation and the
    native content words of what `_state_key` reads (lane ne1-e-records, row
    N253): the adapter's field contents and the learner's class, generation
    word and field contents. Only when `fields` is the adapter's own
    instance dictionary (the one its generation watches; the record holds it)."""
    if not (py_fields(model) is fields) or not records_stampable(model):
        return
    var content = ContentRecord()
    content_fields(content, fields, 4)
    var nk = trees_keys()
    var learner = py_get(fields, nk[].k__learner_)
    if learner is not None:
        content_object(content, learner, 4)
    _ = records_stamped_put(RECORDS_TREES, model, _STATE_STAMP, content^, Python.tuple(fields))


def _state_key(fields: PythonObject) raises -> PythonObject:
    """The identities the state admission below reads: the adapter's stored
    fields and, when present, its learner's class and stored fields. None
    when the learner has no ordinary field dictionary (the full admission
    refuses it)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var key = Python.list()
    trees_key_fields(mods, key, fields)
    var nk = trees_keys()
    var learner = py_get(fields, nk[].k__learner_)
    if learner is not None:
        _ = py_call(key.append, py_type(learner))
        var learner_fields = PythonObject(None)
        try:
            learner_fields = _fields(learner)
        except:
            return PythonObject(None)
        if py_type(learner_fields) is not b.dict:
            return PythonObject(None)
        trees_key_fields(mods, key, learner_fields)
    return key


def _adapter_state(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    classical_check_layout(model, context)
    var fields = _fields(model)
    # Once per stored state (lane perf-trees-owed, 2026-11-06): every public
    # call admitted every adapter field and every learner field (about 60)
    # again. The identity key of both field dictionaries is kept in the
    # native side table; while it matches, the admission below would accept
    # again. The model's own layout check above still runs on every call, and
    # so does the learner's (class-cached) layout check.
    # Generation fast path (lane ne1-e-records, row N253): one word for the
    # adapter plus the learner's native words instead of the ~60-entry key.
    var stamped = records_stamped_get(RECORDS_TREES, model, _STATE_STAMP)
    var nk = trees_keys()
    if stamped is not None and stamped[0] is fields:
        var learner = py_get(fields, nk[].k__learner_)
        if learner is not None:
            classical_check_layout(learner, py_item(context, nk[].k_trees_state_layouts)[py_type(learner)])
        return fields
    var key = _state_key(fields)
    if key is not None:
        var held = trees_side_get(_STATE_SLOT, model)
        if held is not None and trees_key_same(held, key):
            var learner = py_get(fields, nk[].k__learner_)
            if learner is not None:
                classical_check_layout(learner, py_item(context, nk[].k_trees_state_layouts)[py_type(learner)])
            _state_stamp(model, fields)
            return fields
    _adapter_admit(model, fields, context)
    if key is not None:
        _ = trees_side_put(_STATE_SLOT, model, key)
        _state_stamp(model, fields)
    return fields


def _adapter_admit(model: PythonObject, fields: PythonObject, context: PythonObject) raises:
    var b = builtin_types()
    var names = Python.tuple("numeric_mode", "numeric_mode_", "model_", "n_features_in_", "n_classes_",
                             "_label_kind_", "_mojolearn_fitting", "_mojolearn_fitted")
    tree_parameter_storage(model, py_call(b[].t_list, names))
    for i in range(len(names)):  # driver-loop: native prediction and fitted-check scalar state
        if py_contains(fields, names[i]):
            classical_admit_value(fields[names[i]], context)
    var nk = trees_keys()
    if py_contains(fields, nk[].k_classes_):
        classical_admit_value(classifier_label_list(py_item(fields, nk[].k_classes_), context), context)
    if py_contains(fields, nk[].k_feature_names_in_):
        lda_native_labels(py_item(fields, nk[].k_feature_names_in_), context)
    var learner = py_get(fields, nk[].k__learner_)
    if learner is not None:
        _learner_state(learner, context)


def gbdt_adapter_public_operation(model: PythonObject, operation: String, args: PythonObject,
                                 context: PythonObject) raises -> PythonObject:
    # The archive operations historically always refused, without interpreting
    # their path or inspecting fitted state. Keep those explicit public refusals.
    if operation == "trees_public_gbdt_adapter_save":
        raise Error("NotImplementedError: GBDT adapter archives are not implemented; pickle retains adapter state")
    if operation == "trees_public_gbdt_adapter_load":
        raise Error("NotImplementedError: Legacy raw GBDT archives have no adapter vocabulary/parameters")
    var b = native_loaded_module("builtins")
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        raise Error("TypeError: native GBDT adapters require ordinary class metadata")
    var nk = trees_keys()
    var kind = py_get(py_item(context, nk[].k_trees_gbdt_adapter_public_classes), cls)
    if kind is None:
        raise Error("TypeError: native GBDT lifecycle requires a connected adapter class")
    var native = _context(context)
    # `_GBDTAdapter._new_learner(mode)` / `_validate_params()` (lane py-trees,
    # 2026-11-14): the learner the fit builds, before any input or fitted
    # state is read.
    if operation == "trees_public_gbdt_adapter_new_learner":
        return adapter_new_learner(model, args[0], native)
    if operation == "trees_public_gbdt_adapter_validate_params":
        adapter_validate_params(model, native)
        return PythonObject(None)
    var fields = _adapter_state(model, native)
    if operation == "trees_public_gbdt_adapter_is_fitted":
        return tree_is_fitted(model, False)
    var fitting = operation.endswith("_fit")
    if fitting:
        # A refit replaces the state the record holds: forget it now.
        trees_side_drop(_STATE_SLOT, model)
        records_drop(RECORDS_TREES, model, _STATE_STAMP)
    var method = String("fit")
    if not fitting:
        method = "score" if operation.endswith("_score") else ("decision_function" if operation.endswith("_decision") else ("predict_proba" if operation.endswith("_proba") else "predict"))
        classical_require_fitted(model, False, method, native)
    classical_admit_value(args, native)
    var name = classical_estimator_name(model)
    classical_refuse_sparse(args[0], name)
    # One admission of X (admit_f32). The tree conversion preserves NaN
    # (finite=False): a finite-only cast would discard the adapter's
    # documented nan_mode behavior.
    var x = admit_f32(args[0], 2, "X", native, finite=False)
    var classifier = String(kind) == "classifier"
    if fitting:
        var params = _read(model, False, py_item(native, nk[].k_trees_gbdt_parameter_metadata), Python.list())
        classical_admit_value(params, native)
        var loss = _resolved(cls, "_loss", PythonObject(None))
        classical_admit_value(loss, native)
        if py_type(loss) is not b.str:
            raise Error("TypeError: native GBDT adapter loss must be an exact string")
        var y = args[1]
        if classifier:
            lda_native_labels(y, native, True, name)
            var shape = labels_shape_of(y, native)
            if len(shape) == 0 or shape[0] != x.rows:
                raise Error("Found input variables with inconsistent numbers of samples")
            # Preserve the outer validator's column-target flattening (lists
            # stay two-dimensional and retain the adapter's single-label refusal).
            if len(shape) == 2 and shape[1] == 1 and py_type(y) is not b.list and py_type(y) is not b.tuple and py_type(y) is not b.memoryview:
                y = _flatten_labels(y, native)
            if args[3] is not None:
                var pair = _adapter_eval(args[3])
                lda_native_labels(pair[1], native)
        else:
            # `args` (y among them) was admitted above: no second admission walk.
            y = classical_check_y(y, x.rows, name, native, True)
        var saved = py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))
        if py_type(saved) is not b.int:
            raise Error("TypeError: native GBDT fit depth must be an exact integer")
        var depth = Int(py=saved)
        py_setitem(fields, nk[].k__mojolearn_fitting, PythonObject(depth + 1))
        # An estimator with monotone_constraints or interaction_constraints
        # may name features by column name: X's column names are left in
        # `_constraint_names` for this fit only (the learner's unpack reads
        # them when a constraint holds a name). Two dictionary reads per fit
        # otherwise (`gbdt_constraint_names_wanted`).
        var named = gbdt_constraint_names_wanted(fields)
        if named:
            py_setitem(fields, nk[].k__constraint_names, _feature_names(args[0], native))
        var result = PythonObject(None)
        try:
            var inputs = Python.tuple(x.array, y, args[2], args[3])
            result = adapter_classifier_fit(model, inputs, native) if classifier else adapter_regressor_fit(model, inputs, native)
        finally:
            if depth > 0:
                py_setitem(fields, nk[].k__mojolearn_fitting, PythonObject(depth))
            else:
                _ = py_call(fields.pop, "_mojolearn_fitting", PythonObject(None))
            if named:
                _ = py_call(fields.pop, "_constraint_names", PythonObject(None))
        if classifier:
            classifier_after_fit(fields, args[0], native)
        else:
            var names = _feature_names(args[0], native)
            if names is None:
                _ = py_call(fields.pop, "feature_names_in_", PythonObject(None))
            else:
                py_setitem(fields, nk[].k_feature_names_in_, names)
            py_setitem(fields, nk[].k__mojolearn_fitted, PythonObject(True))
        _ = x
        return result
    if py_contains(fields, nk[].k_n_features_in_):
        classical_check_width(x.cols, Int(py=py_item(fields, nk[].k_n_features_in_)), name)
    estimator_feature_check(model, fields, args[0], native)
    var result = PythonObject(None)
    if method == "score":
        if classifier:
            lda_native_labels(args[1], native)
        result = gbdt_adapter_score(model, Python.tuple(x.array, args[1], args[2]), native)
    elif operation.endswith("_decision") or operation.endswith("_regression_predict"):
        result = adapter_decision_function(model, x.array, native)
    elif operation.endswith("_proba"):
        result = adapter_predict_proba(model, x.array, native)
    elif operation.endswith("_predict"):
        result = adapter_predict(model, x.array, native)
    else:
        raise Error("unknown native GBDT adapter operation " + operation)
    _ = x
    return parallel_public_result(result, method, kind, native)


# ------------------------------------------------ GradientBoosting (legacy)
#
# `GradientBoosting`, `OrderedRMSE` and `ExperimentalTwoLevelFeatureFreq`
# (python/mojolearn/ensemble.py) are `_mojolearn_native_public`: each public
# fit/predict/predict_proba is one call here, and this envelope does what the
# former _mode class-creation wrappers did around the unchanged inner owners
# (gbdt_fit, ordered_rmse_fit, feature_freq_fit, gbdt_predict,
# gbdt_predict_proba): the NotFittedError check, scikit-learn's X admission
# (sparse, rank, emptiness), a column-vector y raveled with its warning, the
# fit depth and fitted flag, feature_names_in_, the fitted width and feature
# names at predict, and NumPy results for callers outside the package. These
# classes declare no _estimator_type, so no output is widened.


def _gbdt_model_class(cls: PythonObject, context: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    var nk = trees_keys()
    var classes = py_item(context, nk[].k_trees_classes)
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    for i in range(len(ancestry)):  # driver-loop: over the model's class ancestry, to its connected GBDT base
        var kind = py_get(classes, ancestry[i])
        if kind is not None and String(kind) == "gbdt":
            return True
    return False


def _gbdt_model_y(y: PythonObject, rows: Int, model: PythonObject, fields: PythonObject,
                  name: String, native: PythonObject) raises -> PythonObject:
    """_sk_validate._check_y for these classes (no estimator kind): a
    non-list column-vector y is raveled with scikit-learn's conversion
    warning unless the loss is multi-target. The inner fit owns every other
    target refusal."""
    var b = native_loaded_module("builtins")
    if y is None or py_type(y) is b.list or py_type(y) is b.tuple or py_type(y) is b.memoryview:
        return y
    var nk = trees_keys()
    var loss = py_get(fields, nk[].k_loss)
    if loss is not None and _gbdt_in(loss, py_item(_gbdt_tables(native), nk[].k_multi_regression_losses)):
        return y
    var column = False
    var y_rows = rows
    try:
        var yv = classical_view(y, native, "y")
        column = Int(py=yv.ndim) == 2 and Int(py=yv.shape[1]) == 1
        if y_rows < 0:
            # X has categorical columns and was not viewed as numbers: the
            # column's own length here; gbdt_fit compares y with X's rows.
            y_rows = Int(py=yv.shape[0])
        _ = yv^
    except:
        # not a numeric array: the inner fit reports it in its own words
        return y
    if not column:
        return y
    return classical_check_y(y, y_rows, name, native)


def gbdt_model_public_operation(model: PythonObject, operation: String, args: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        raise Error("TypeError: native GradientBoosting requires ordinary class metadata")
    if not _gbdt_model_class(cls, context):
        raise Error("TypeError: native GradientBoosting lifecycle requires the connected GradientBoosting base")
    if py_type(args) is not b.tuple or len(args) < 1:
        raise Error("TypeError: native GradientBoosting operations take their argument tuple")
    var native = _context(context)
    var fields = _fields(model)
    var name = classical_estimator_name(model)
    var fitting = operation.endswith("_fit")
    var method = String("fit")
    var nk = trees_keys()
    if not fitting:
        method = "predict_proba" if operation.endswith("_proba") else "predict"
        classical_require_fitted(model, False, method, native)
        if Bool(py=py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))):
            # a fit's own predict sees its validated input, as before
            if method == "predict_proba":
                return gbdt_predict_proba(model, args[0], context)
            return gbdt_predict(model, args[0], context)
    classical_refuse_sparse(args[0], name)
    # Categorical X (pv-categories, 2026-11-22): a fit with cat_features, or
    # a predict of a model that carries a category map, may hold text, None,
    # bytes, NumPy scalars, pandas object / string / Categorical / Arrow
    # columns in its categorical columns. Those forms are admitted by
    # gbdt_category_admit inside gbdt_fit / gbdt_predict
    # (bindings/gbdt_category_unpack.mojo), which also checks the rank, the
    # rows of y and the fitted width. A numeric view here refused every one
    # of them ("inputs must contain numeric scalars") before the category
    # admission ran. One dict read per call with the held key.
    var categorical = False
    if fitting:
        if operation == "trees_public_gbdt_model_fit":
            var cat = py_get(fields, nk[].k_cat_features)
            categorical = cat is not None and Bool(py=py_call(b.bool, cat))
    else:
        categorical = py_get(fields, nk[].k_category_map_) is not None
    var rows = -1
    var cols = -1
    if not categorical:
        var view = classical_view(args[0], native, "X")
        if Int(py=view.ndim) != 2:
            raise Error("X must be 2-D")
        rows = Int(py=view.shape[0])
        cols = Int(py=view.shape[1])
        _ = view^
    if fitting:
        var inputs = args
        if len(args) >= 2:
            var y = _gbdt_model_y(args[1], rows, model, fields, name, native)
            if y is not args[1]:
                var items = py_call(b.list, args)
                py_setitem(items, PythonObject(1), y)
                inputs = py_call(b.tuple, items)
        var saved = py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))
        if py_type(saved) is not b.int:
            raise Error("TypeError: native GradientBoosting fit depth must be an exact integer")
        var depth = Int(py=saved)
        py_setitem(fields, nk[].k__mojolearn_fitting, PythonObject(depth + 1))
        # X's column names for a fit whose constraints may name features
        # (see the adapter fit above); two dictionary reads per fit otherwise.
        var named = gbdt_constraint_names_wanted(fields)
        if named:
            py_setitem(fields, nk[].k__constraint_names, _feature_names(args[0], native))
        var result = PythonObject(None)
        try:
            if operation == "trees_public_gbdt_model_fit":
                result = gbdt_fit(model, inputs, context)
            elif operation == "trees_public_gbdt_model_ordered_fit":
                result = ordered_rmse_fit(model, inputs, context)
            elif operation == "trees_public_gbdt_model_feature_freq_fit":
                result = feature_freq_fit(model, inputs, context)
            else:
                raise Error("unknown native GradientBoosting operation " + operation)
        finally:
            # `_fields` again: a fit may replace the instance dictionary's contents
            var after = _fields(model)
            if depth > 0:
                py_setitem(after, nk[].k__mojolearn_fitting, PythonObject(depth))
            else:
                _ = py_call(after.pop, "_mojolearn_fitting", PythonObject(None))
            if named:
                _ = py_call(after.pop, "_constraint_names", PythonObject(None))
        var state = _fields(model)
        py_setitem(state, nk[].k__mojolearn_fitted, PythonObject(True))
        var names = _feature_names(args[0], native)
        if names is None:
            _ = py_call(state.pop, "feature_names_in_", PythonObject(None))
        else:
            py_setitem(state, nk[].k_feature_names_in_, names)
        return result
    var fitted = py_get(fields, nk[].k_n_features_in_)
    if not categorical and fitted is not None and py_type(fitted) is b.int:
        classical_check_width(cols, Int(py=fitted), name)
    estimator_feature_check(model, fields, args[0], native)
    var result = PythonObject(None)
    if operation == "trees_public_gbdt_model_proba":
        result = gbdt_predict_proba(model, args[0], context)
    elif operation == "trees_public_gbdt_model_predict":
        result = gbdt_predict(model, args[0], context)
    else:
        raise Error("unknown native GradientBoosting operation " + operation)
    _ = rows
    return parallel_public_result(result, method, PythonObject(None), native)
