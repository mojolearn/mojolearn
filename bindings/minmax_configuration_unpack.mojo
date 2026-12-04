# SPDX-License-Identifier: Apache-2.0
"""MinMaxScaler's configuration, image selection and fit publication (UNPACK / PACK), moved unchanged out of
bindings/minmax_native_door.mojo (lane pyout-w4-L6, wave 4b) so that the door, the member boundary
(providers/python/member_scaler_boundary_door.mojo), the public adapter (providers/python/scaler_minmax_public_door.mojo)
and the shard worker share one copy without an import cycle (the door imports the adapter).

SERIAL BY NATURE: a few record reads per operation, in no loop.
"""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types, read_int
from bindings.py_balanced import py_type, py_get, py_setitem, py_item
from bindings.scaler_native_run import scaler_host_refuse, minmax_range_plan, SCALER_MODE_FAST, SCALER_MODE_IDENTICAL
from bindings.scaler_native_door import _copy_row, scaler_answered_mode
from bindings.scaler_lifecycle_native_door import _entries
from bindings.minmax_metadata_unpack import _flag
from bindings.minmax_metadata_pack import minmax_range_pair
from bindings.minmax_keys_unpack import minmax_keys
from bindings.classical_arrays_door import classical_is_array, classical_c_order
from bindings.classical_pandas_door import classical_admit_value
from bindings.scaler_route_unpack import scaler_selection_held, scaler_selection_keep, scaler_route_refuse_fast

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]


def _configuration_mode(var mode: PythonObject, context: PythonObject) raises -> PythonObject:
    if mode is None:
        var nk = minmax_keys()
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    return scaler_answered_mode(mode, builtin_types())


def _configuration(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = minmax_keys()
    var copy = _flag(py_item(fields, nk[].k_copy),"copy",context)
    var clip = _flag(py_item(fields, nk[].k_clip),"clip",context)
    var mode = _configuration_mode(py_item(fields, nk[].k_numeric_mode),context)
    var pair = minmax_range_pair(py_item(fields, nk[].k_feature_range),context)
    # RUN: the Float32 bounds and their refusals (bindings/scaler_native_run.mojo).
    var bounds = minmax_range_plan(Float64(py=pair[0]), Float64(py=pair[1]))
    # Own completed native scalars for the whole operation. Neither publication
    # nor a combined-fit fallback may reread mutable constructor settings.
    return Python.tuple(mode,Float64(bounds.lower),Float64(bounds.upper),copy,clip)


def _features(fields: PythonObject) raises -> Int:
    var nk = minmax_keys()
    return read_int(py_item(fields, nk[].k_n_features_in_), builtin_types(),
                    "TypeError: MinMaxScaler n_features_in_ must remain a native integer")


def _statistic(value: PythonObject, d: Int, name: String, context: PythonObject) raises -> PythonObject:
    classical_admit_value(value,context)
    if not classical_is_array(value,context):
        raise Error("MinMaxScaler " + name + " must remain a finite contiguous Float32 feature vector")
    if String(value.dtype) != "<f4" or Int(py=value.ndim) != 1 or Int(py=value.size) != d or not classical_c_order(value,context):
        raise Error("MinMaxScaler " + name + " must remain a finite contiguous Float32 feature vector")
    return value


def _publish_extrema(fields: PythonObject, rows: List[Float32], d: Int, context: PythonObject) raises:
    """PACK: the five published MinMax rows (core `scaler_minmax_keep_extrema`)."""
    var rp = F32P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var names = Python.tuple("data_min_","data_max_","data_range_","scale_","min_")
    for k in range(5):  # small-loop(stats: five native statistic row publications)
        py_setitem(fields,names[k],_copy_row(rp+k*d,d,context))
    _ = rows


def minmax_fit_publish(fields: PythonObject, rows: List[Float32], n: Int, d: Int, configuration: PythonObject,
                       context: PythonObject) raises:
    """PACK: a MinMaxScaler fit's fitted fields; shared by the member boundary's
    copying pack and the shard worker."""
    _publish_extrema(fields, rows, d, context)
    var nk = minmax_keys()
    py_setitem(fields,nk[].k_n_features_in_,d)
    py_setitem(fields,nk[].k_n_samples_seen_,n)
    py_setitem(fields,nk[].k_numeric_mode_,configuration[0])
    py_setitem(fields,nk[].k_feature_range_,Python.tuple(configuration[1],configuration[2]))
    py_setitem(fields,nk[].k_clip_,configuration[4])


def _minmax_entries(mode: PythonObject, context: PythonObject) raises -> PythonObject:
    if py_type(mode) is not builtin_types()[].t_str:
        raise Error("TypeError: MinMaxScaler numeric_mode_ must remain a native string")
    var nk = minmax_keys()
    # RUN: the explicit host's refusal (the word is not yet validated here: `_entries` refuses any other).
    scaler_host_refuse(Bool(py=py_get(context,nk[].k_scaler_explicit_host,False)),
                       SCALER_MODE_IDENTICAL if String(mode) == "identical" else SCALER_MODE_FAST,
                       "HostMinMaxScaler runs identical only on the host")
    return _entries(mode,context)


def _minmax_entries(model: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_minmax_entries` of an estimator's operation: the selection its device
    route holds for `mode` (one record read and pointer compares), or the
    selection made here by the same checks, in their order and words, and
    kept in the route. A scratch model without a route (partial_fit's batch)
    selects as before."""
    var held = scaler_selection_held(model, mode, context)
    if held is not None:
        return held
    scaler_route_refuse_fast(model, mode, context)
    var entries = _minmax_entries(mode, context)
    scaler_selection_keep(model, mode, entries, context)
    return entries
