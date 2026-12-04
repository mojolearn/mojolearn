# SPDX-License-Identifier: Apache-2.0
# Native Normalizer fit/fit_transform envelope, including the former _mode
# validation and fitting-depth wrapper. The optional target is validated but
# never used in normalization, and fit_params remain intentionally ignored.
# The PACK half of the former `bindings/prep_normalizer_fit.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/prep_normalizer_fit_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains
from bindings.mode_metadata_native_door import _fields, _truth
from bindings.prep_normalizer_lifecycle_unpack import _normalizer_norm
from bindings.prep_normalizer_lifecycle_pack import _setting, _class_setting, _tags, _native_entries
from providers.python.prep_normalizer_public_door import normalizer_member_fit
from bindings.prep_fit_error_pack import prep_fit_error
from bindings.parallel_public_result_door import parallel_public_result
from providers.python.prep_transform_pyapi_unpack import prep_transform_snapshot
from providers.python.prep_transform_pyapi_pack import prep_transform_values
from providers.python.array_metadata_pyapi_door import ArrayPin
from providers.python.prep_target_pyapi_pack import prep_ignored_target


from bindings.prep_normalizer_fit_unpack import (
    _finish_depth,
    _process_mode,
    _publication,
)
from bindings.prep_keys_unpack import prep_keys
from bindings.py_balanced import py_item


def _target_tags(model: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    var tags = _class_setting(model, "_sklearn_target_tags", Python.dict())
    if py_type(tags) is not b[].t_dict:
        raise Error("TypeError: native Normalizer target tags require an ordinary dictionary")
    var keys = py_call(b[].t_list, tags)
    for i in range(len(keys)):  # driver-loop: admit static target names before lookup
        if py_type(keys[i]) is not b[].t_str:
            raise Error("TypeError: native Normalizer target tags require exact string keys")
    return py_call(b[].t_dict, tags)


def normalizer_fit(model: PythonObject, source: PythonObject, target: PythonObject,
                   project: Bool, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var b = builtin_types()
    var state = _fields(model)
    var fields = py_call(b[].t_dict, state)
    var mode = _process_mode(context)
    var missing = Python.list()
    var norm = py_get(fields, nk[].k_norm, missing)
    var previous = py_get(fields, nk[].k__mojolearn_fitting, 0)
    var nested = _truth(previous)
    var name = String(py_type(model).__name__)
    var tags = _tags(model, fields)
    var targets = _target_tags(model)
    var validate = not nested and _truth(py_get(tags, nk[].k_two_d_array, True)) and not _truth(py_get(tags, nk[].k_one_d_array, False))
    var scan = not _truth(py_get(tags, nk[].k_allow_nan, False))
    var sparse = _truth(py_get(tags, nk[].k_sparse, False))
    # _sk_validate._check_y's required default follows _estimator_type.
    # Only exact strings are compared natively; other values would run
    # Python equality hooks.
    var estimator_type = _setting(model, fields, "_estimator_type", PythonObject(None))
    if estimator_type is not None and py_type(estimator_type) is not b[].t_str:
        raise Error("TypeError: native Normalizer fit requires an exact string estimator type")
    var classifier = estimator_type is not None and String(estimator_type) == "classifier"
    var regressor = estimator_type is not None and String(estimator_type) == "regressor"
    var required = _truth(py_get(targets, nk[].k_required, PythonObject(classifier or regressor)))
    var multi = _truth(py_get(targets, nk[].k_multi_output, False))
    # Hooks are captured/admitted before any input conversion or native entry
    # can release the GIL. This operation has no dynamic Python metadata work.
    if not nested and scan and _setting(model, fields, "_mojolearn_allows_nan", PythonObject(None)) is not None:
        raise Error("TypeError: native Normalizer validation requires static input tags; Python allow-NaN hooks cannot execute")
    if not nested and _setting(model, fields, "_sklearn_instance_target_tags", PythonObject(None)) is not None:
        raise Error("TypeError: native Normalizer validation requires static target tags; Python target-tag hooks cannot execute")
    if _setting(model, fields, "_mojolearn_after_fit", PythonObject(None)) is not None:
        raise Error("TypeError: native Normalizer fit cannot invoke Python after-fit hooks")
    var pin = ArrayPin()
    var snapshot = prep_transform_snapshot(source, name, validate, scan, context, pin, sparse, not nested)
    # _check_X's object/string buffers have no numeric Check.info. Sparse
    # descriptions retain their length even when static rank tags opt out.
    var numeric = (snapshot.dtype_number >= 0 and snapshot.dtype_number <= 13) or snapshot.dtype_number == 23 or snapshot.dtype_number == -103
    var described = (validate and numeric) or (not nested and snapshot.dtype_number == -101)
    var rows = snapshot.shape[0] if described and len(snapshot.shape) > 0 else -1
    var small_rows = rows if described and len(snapshot.shape) == 2 else -1
    var small_cols = snapshot.shape[1] if described and len(snapshot.shape) == 2 else -1
    var target_keep = target
    if not nested and classifier and target is not None:
        # The old classifier label path (integral float labels, classes_
        # wrapping) is not part of this unsupervised operation.
        raise Error("TypeError: native Normalizer fit does not run classifier label validation")
    if not nested:
        target_keep = prep_ignored_target(target, rows, required, multi, name, context)
    if py_type(previous) is not b[].t_int and py_type(previous) is not b[].t_bool and py_type(previous) is not b[].t_float:
        raise Error("TypeError: native Normalizer fitting depth requires a native number")
    var started = previous + PythonObject(1)
    var remaining = started - PythonObject(1)
    _publication(state)
    py_setitem(state, nk[].k__mojolearn_fitting, started)
    var result = model
    try:
        var entries = _native_entries(mode, context)
        var values = prep_transform_values(snapshot, pin, context)
        if norm is missing:
            norm = py_item(fields, nk[].k_norm)
        var code = _normalizer_norm(norm)
        var n = snapshot.source.rows
        var d = snapshot.source.cols
        # Preserve the old _fit publication point: combined-transform failure
        # retains these learned fields, but does not set a new success flag.
        _publication(state)
        py_setitem(state, nk[].k_n_features_in_, d)
        py_setitem(state, nk[].k_numeric_mode_, mode)
        # RUN on the Prep member (lane pyout-w4e-L6; the door's `_normalizer_apply` moved there): a fit records the
        # width in a new held state; fit_transform also normalizes the rows into the door's arena.
        var output = normalizer_member_fit(model, fields, mode, values, n, d, code, entries, context, project)
        if project:
            result = output
            # PublicOutputsMixin installs this conversion before _track_fit
            # wraps fit_transform, so output failure is still a failed fit.
            result = parallel_public_result(result, "fit_transform", PythonObject(None), context)
        _ = values^
    except error:
        if not nested:
            prep_fit_error(error^, name, small_rows, small_cols)
        else:
            raise error^
    finally:
        _finish_depth(state, remaining)
    py_setitem(state, nk[].k__mojolearn_fitted, True)
    if not nested:
        # before_fit's old _array_like had already removed DataFrame column
        # labels. Preserve that behavior, including removal on successful refit.
        _ = py_call(state.pop, "feature_names_in_", PythonObject(None))
    _ = target_keep^
    _ = snapshot^
    _ = pin
    return result
