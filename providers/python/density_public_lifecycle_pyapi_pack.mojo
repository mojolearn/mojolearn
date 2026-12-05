# SPDX-License-Identifier: Apache-2.0
# DBSCAN and KernelDensity public lifecycle, including retained state ownership.
# Python submits the original arguments once; this owner selects native entries,
# admits metadata, tracks fitting and publishes the completed public result.
# The PACK half of the former `providers/python/density_public_lifecycle_pyapi.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `providers/python/density_public_lifecycle_pyapi_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_setitem
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.cluster_side_records_unpack import cluster_is_subclass, cluster_refuse_fit_callbacks
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_validate_unpack import classical_check_x, classical_estimator_name
from bindings.classical_validate_run import classical_check_width
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.native_array_view_pack import native_array_ndarray_view
from bindings.dbscan_public_native_pack import cfb_dbscan_operation
from bindings.kde_public_native_pack import neighbors_kde_operation
from bindings.kde_public_native_unpack import _kde_release
from bindings.member_held_view_door import member_held_drop
from bindings.kde_admission_boundary_unpack import kde_admission_hit, kde_admission_remember, kde_admission_drop
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from providers.python.host_estimator_binding_pyapi_door import host_estimator_binding
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from providers.python.device_route_boundary_door import device_route_clear
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside, estimator_feature_check, estimator_fit_begin, estimator_fit_end, estimator_fit_complete
from providers.python.estimator_tabular_boundary_pyapi_unpack import _target, _refusal


from bindings.operation_names_density import (
    DENSITY_OPN_FAMILY_DENSITY_DBSCAN_INITIALIZE, DENSITY_OPN_FAMILY_DENSITY_DBSCAN_GETSTATE,
    DENSITY_OPN_FAMILY_DENSITY_DBSCAN_SETSTATE, DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT,
    DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT_PREDICT, DENSITY_OPN_FAMILY_DENSITY_DBSCAN_PREDICT,
    DENSITY_OPN_FAMILY_DENSITY_KDE_INITIALIZE, DENSITY_OPN_FAMILY_DENSITY_KDE_GETSTATE,
    DENSITY_OPN_FAMILY_DENSITY_KDE_SETSTATE, DENSITY_OPN_FAMILY_DENSITY_KDE_SAMPLE,
    DENSITY_OPN_FAMILY_DENSITY_KDE_RELEASE, DENSITY_OPN_FAMILY_DENSITY_KDE_FIT,
    DENSITY_OPN_FAMILY_DENSITY_KDE_SCORE)
from bindings.operation_names_cfb import (
    CFB_OPN_FAMILY_CFB_DBSCAN_FIT, CFB_OPN_FAMILY_CFB_DBSCAN_FIT_PREDICT, CFB_OPN_FAMILY_CFB_DBSCAN_PREDICT)
from providers.python.density_public_lifecycle_pyapi_unpack import (
    _admit,
    _keys,
    _resident,
)
from bindings.cluster_keys_unpack import cluster_keys
from bindings.py_balanced import py_item


def _initialize(model: PythonObject, args: PythonObject, names: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    # `device` is the constructor's last value, outside the names every
    # operation admits again: an instance without the field runs this
    # installation's device. Its check is the shared constructor door's (the
    # public constructor is the full-reset native constructor); a constructor
    # run again on a live estimator drops its binding route.
    if len(args) != len(names) + 1:
        raise Error("TypeError: density constructor argument count differs from its native schema")
    var values = List[PythonObject]()
    for i in range(len(names)):  # driver-loop: fixed constructor parameter schema
        var value = args[i]
        if String(names[i]) == "numeric_mode" and value is None:
            value = family_raw_get_or(model, "numeric_mode", PythonObject(None))
        if py_contains(fields, names[i]) and fields[names[i]] is not value:
            native_release_admit(fields[names[i]], context)
        values.append(value)
    for i in range(len(names)):  # driver-loop: publish only after every replaced owner passed admission
        py_setitem(fields, names[i], values[i])
    py_setitem(fields, PythonObject("device"), args[len(names)])
    device_route_clear(model)
    return PythonObject(None)


def _state(model: PythonObject, args: PythonObject, dbscan: Bool, restore: Bool, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    # DBSCAN has no resident field since lane typed-core-L4 wave 4d (its member state owns the core
    # rows; the hold re-imports a restored model once): its state is the fields as they are.
    var resident_name = String("") if dbscan else String("_resident")
    if not restore:
        var state = py_call(builtin_types()[].t_dict, fields)
        if not dbscan:
            _ = py_call(state.pop, resident_name, PythonObject(None))
        return state
    var state = args[0]
    var keys = _keys(state)
    # All old owners are retained until admission completes; incoming values
    # remain owned by the caller's exact state dictionary throughout publication.
    for i in range(len(keys)):  # driver-loop: restoring ordinary stored values never invokes input protocols
        if String(keys[i]) != resident_name and py_contains(fields, keys[i]) and fields[keys[i]] is not state[keys[i]]:
            native_release_admit(fields[keys[i]], context)
    if not dbscan:
        _resident(py_get(fields, resident_name), dbscan, context)
        _kde_release(fields)
    lifecycle_admit_fields(fields)
    lifecycle_admit_fields(state)
    for i in range(len(keys)):  # driver-loop: native pickle restoration after complete replacement admission
        if String(keys[i]) != resident_name:
            # Quiet native handle teardown may release the GIL. Admit any
            # intervening replacement before publication drops its owner.
            if py_contains(fields, keys[i]) and fields[keys[i]] is not state[keys[i]]:
                native_release_admit(fields[keys[i]], context)
            py_setitem(fields, keys[i], state[keys[i]])
    if not dbscan:
        _resident(py_get(fields, resident_name), dbscan, context)
        py_setitem(fields, resident_name, PythonObject(None))
    return PythonObject(None)


# Both families use the same weak native metadata/content registry. The
# historical KDE helper/type name is retained to keep one canonical owner.
comptime _DBSCAN_ADMIT_SLOT = "dbscan_density_admitted_v2"
comptime _KDE_ADMIT_SLOT = "kde_density_admitted_v2"


def density_unknown_operation(operation: String) raises:
    """A `family_density_*` name the operation table does not hold (the
    shells pass table names only): the text the owner it reached raised
    (the DBSCAN and KernelDensity owners named the operation they were
    given; any other name has the family door's text)."""
    if operation.startswith("family_density_dbscan_"):
        raise Error("RuntimeError: unknown DBSCAN operation family_cfb_dbscan_"
                    + String(operation[byte=String("family_density_dbscan_").byte_length():]))
    if operation.startswith("family_density_kde_"):
        raise Error("RuntimeError: unknown neighbors operation family_xn_kde_"
                    + String(operation[byte=String("family_density_kde_").byte_length():]))
    raise Error("RuntimeError: unknown family operation " + operation)


def _density_method(operation: Int) -> String:
    """The public method of a fit or query, for the not-fitted text (a
    static literal; it was a slice of the name per call)."""
    if operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT or operation == DENSITY_OPN_FAMILY_DENSITY_KDE_FIT:
        return "fit"
    if operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT_PREDICT:
        return "fit_predict"
    if operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_PREDICT:
        return "predict"
    if operation == DENSITY_OPN_FAMILY_DENSITY_KDE_SCORE:
        return "score"
    return "score_samples"


def density_public_operation(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is the leaf code of bindings/operation_names_density.mojo
    (lane bw2-cluster: it was the name, sliced to a method String per call
    and matched by up to eleven compares; the owner's name was concatenated
    per call). DBSCAN 0-5, KernelDensity 6-13: each block's initialize,
    getstate and setstate first, then the fits and queries."""
    classical_connect_numpy(context)
    var b = builtin_types()
    if py_type(args) is not b[].t_tuple:
        raise Error("TypeError: density public arguments require an exact tuple")
    var dbscan = operation <= DENSITY_OPN_FAMILY_DENSITY_DBSCAN_PREDICT
    var nk = cluster_keys()
    var owner = py_item(context, nk[].k_density_dbscan_class) if dbscan else py_item(context, nk[].k_density_kde_class)
    # Passive subclasses are accepted: CPython's MRO test
    # (bindings/cluster_side_records.mojo), not a Python-level walk.
    if not cluster_is_subclass(py_type(model), owner):
        raise Error("TypeError: density execution requires its connected estimator class")
    lifecycle_admit_fields(py_fields(model))
    var names = py_item(context, nk[].k_density_dbscan_parameters) if dbscan else py_item(context, nk[].k_density_kde_parameters)
    if operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_INITIALIZE or operation == DENSITY_OPN_FAMILY_DENSITY_KDE_INITIALIZE:
        return _initialize(model, args, names, context)
    if (operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_GETSTATE or operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_SETSTATE
            or operation == DENSITY_OPN_FAMILY_DENSITY_KDE_GETSTATE or operation == DENSITY_OPN_FAMILY_DENSITY_KDE_SETSTATE):
        return _state(model, args, dbscan, operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_SETSTATE
                      or operation == DENSITY_OPN_FAMILY_DENSITY_KDE_SETSTATE, context)
    if operation == DENSITY_OPN_FAMILY_DENSITY_KDE_SAMPLE:
        raise Error("NotImplementedError: mojolearn KernelDensity: sample() is not implemented (drawing new points from the fitted density); score_samples() and score() are")
    if operation == DENSITY_OPN_FAMILY_DENSITY_KDE_RELEASE:
        var fields = py_fields(model)
        _resident(py_get(fields, nk[].k__resident), False, context)
        _kde_release(fields)
        # Lane typed-core-L4 wave 5: the resident fit is the held member state's (its first query uploads it):
        # dropping the record frees it, as the old release dropped `_resident`; the next query re-borrows `_x`.
        member_held_drop(model)
        return PythonObject(None)
    # Every code left is a fit or a query (the old chain's other names are
    # not in the table and are refused at the family door).
    var fitting = (operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT or operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT_PREDICT
                   or operation == DENSITY_OPN_FAMILY_DENSITY_KDE_FIT)
    var query = not fitting
    var slot = String(_DBSCAN_ADMIT_SLOT) if dbscan else String(_KDE_ADMIT_SLOT)
    var recorded = _admit(model, names, dbscan, fitting, context, slot)
    var fields = py_fields(model)
    if fitting:
        # A fit replaces the fitted state: release the old record now.
        kde_admission_drop(model, slot)
    # A saved-host class keeps its CPU owner; every other estimator takes the
    # image of its own binding route (its device and mode: one record read and
    # pointer compares on a hit). `host_estimator_binding_current` selected
    # the PROCESS set here on every call, whatever the estimator's device.
    var mode = py_get(fields, nk[].k_numeric_mode)
    var binding = host_estimator_binding(model, "_mojolearn_density", mode, context)
    if binding is None:
        binding = estimator_binding_routed(model, mode, "_mojolearn_density", context)
    if not dbscan:
        # KDE already owns fitted tracking, y admission and public outputs in
        # the shared neighbor lifecycle. Preserve that compiled owner once.
        var prepared = Python.tuple(binding, args[0], args[2], args[1]) if fitting else Python.tuple(binding, args[0])
        if query and not recorded:
            # Stamp admitted state before RUN. Concurrent replacement while
            # RUN releases the GIL must never become a freshly admitted record.
            kde_admission_remember(model, names, True, _KDE_ADMIT_SLOT, context)
        # The neighbors owner still takes the name (its lane converts it):
        # a static literal per code, not a String concatenated per call.
        var kde = String("family_xn_kde_fit") if fitting else (
            String("family_xn_kde_score") if operation == DENSITY_OPN_FAMILY_DENSITY_KDE_SCORE
            else String("family_xn_kde_score_samples"))
        return neighbors_kde_operation(model, kde, prepared, context)
    var outside = estimator_outside()
    var depth_value = Int(py=py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0)))
    if not fitting:
        classical_require_fitted(model, False, _density_method(operation), context)
    var source = args[0]
    var name = classical_estimator_name(model)
    var x = classical_check_x(source, name, context)
    var rows = Int(py=x.shape[0])
    var columns = Int(py=x.shape[1])
    if depth_value == 0:
        if fitting:
            _target(args[1], rows, name, context)
        else:
            var width = py_get(fields, nk[].k_n_features_in_)
            if py_type(width) is b[].t_int:
                classical_check_width(columns, Int(py=width), name)
            estimator_feature_check(model, fields, source, context)
    # The fourth element tells bindings/cfb_dbscan.mojo that `x` is this
    # door's admitted X (classical_check_x above), so the fit does not
    # snapshot and finite-scan it a second time.
    var prepared = Python.tuple(binding, x, args[2], PythonObject(True)) if fitting else Python.tuple(binding, x)
    if fitting:
        classical_admit_value(args[2], context)
    var depth = estimator_fit_begin(fields) if fitting else 0
    var result = PythonObject(None)
    if query and not recorded:
        kde_admission_remember(model, names, True, slot, context)
    try:
        var owner = CFB_OPN_FAMILY_CFB_DBSCAN_FIT if operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT else (
            CFB_OPN_FAMILY_CFB_DBSCAN_FIT_PREDICT if operation == DENSITY_OPN_FAMILY_DENSITY_DBSCAN_FIT_PREDICT
            else CFB_OPN_FAMILY_CFB_DBSCAN_PREDICT)
        result = cfb_dbscan_operation(model, owner, prepared, context)
    except error:
        var refused = _refusal(error, fitting, depth_value > 0, rows, columns, name)
        raise refused^
    finally:
        if fitting:
            estimator_fit_end(model, depth)
    if fitting:
        estimator_fit_complete(model, source, False, context)
    if outside and py_type(result) is py_item(context, nk[].k_array_class) and py_get(context, nk[].k_ndarray) is not None:
        return native_array_ndarray_view(result, context)
    return result
