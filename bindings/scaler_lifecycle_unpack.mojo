# SPDX-License-Identifier: Apache-2.0
# StandardScaler's lifecycle helpers shared with the public adapters
# (providers/python/scaler_standard_public_door.mojo, scaler_minmax_public_door.mojo)
# and bindings/minmax_configuration_unpack.mojo: entry selection, the mode
# answer, the fitted and feature reads, the write-back and the statistic
# admission. Moved unchanged from bindings/scaler_lifecycle_native_door.mojo
# (lane pyout-w4d-L6). A leaf: it imports neither the scaler doors nor the
# adapters or the member boundary, so they import it without a cycle (AGENTS.md
# part 6). The door imports these names back for its own callers.
from std.python import PythonObject
from bindings.py_scalars import builtin_types, read_int
from bindings.scaler_native_run import scaler_mode_code, scaler_host_refuse
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains, py_item
from bindings.classical_arrays_door import classical_is_array, classical_c_order
from bindings.classical_pandas_door import native_pandas_exact, classical_admit_value
from bindings.prep_entry_cache_unpack import prep_mode_checked
from bindings.sequential_admission_door import _ordinary_torch
from bindings.native_torch_admission_door import native_torch_numpy
from providers.python.preprocessing_input_pyapi_door import scaler_snapshot_write_back
from bindings.scaler_door_unpack import _bool, scaler_answered_mode
from bindings.scaler_keys_unpack import scaler_keys
from bindings.scaler_route_unpack import scaler_selection_held, scaler_selection_keep, scaler_route_refuse_fast


def _entries(mode: PythonObject, context: PythonObject) raises -> PythonObject:
    var bt = builtin_types()
    if py_type(mode) is not bt[].t_str:
        raise Error("numeric_mode must be fast, identical or None")
    # RUN: the mode word (fast 0, identical 1: the probe's expected answer) and the explicit host's refusal.
    var code = scaler_mode_code(String(mode))
    var nk = scaler_keys()
    scaler_host_refuse(Bool(py=py_get(context,nk[].k_scaler_explicit_host,False)), code,
                       "HostStandardScaler runs identical only on the host")
    var entries = py_item(context, nk[].k_scaler_bindings)[mode]
    if py_type(entries) is bt[].t_str:
        raise Error("ImportError: " + String(entries))
    # The two mode probes run once per binding (prep_entry_cache).
    if not prep_mode_checked(entries, code):
        raise Error("RuntimeError: Scaler native numeric mode disagrees with requested mode")
    return entries


def scaler_entries(model: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_entries` of an estimator's operation: the selection its device route
    holds for `mode` (one record read and pointer compares; no dictionary
    read, mode probe or String build), or the selection made here by
    `_entries`' own checks, in its order and words, and kept in the route.
    `device="cpu"` with the fast mode is refused in the shared words first."""
    var held = scaler_selection_held(model, mode, context)
    if held is not None:
        return held
    scaler_route_refuse_fast(model, mode, context)
    var entries = _entries(mode, context)
    scaler_selection_keep(model, mode, entries, context)
    return entries


def _mode(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = scaler_keys()
    _ = _bool(py_item(fields, nk[].k_copy), context)
    _ = _bool(py_item(fields, nk[].k_with_mean), context)
    _ = _bool(py_item(fields, nk[].k_with_std), context)
    var mode = py_item(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    return _answered_mode(mode)


def _answered_mode(requested: PythonObject) raises -> PythonObject:
    """`scaler_answered_mode` (bindings/scaler_door_unpack.mojo): the one copy. Shared by StandardScaler (`_mode`)
    and MaxAbsScaler/RobustScaler (`scaler_requested_mode`); once per fit, in no loop."""
    return scaler_answered_mode(requested, builtin_types())


def scaler_requested_mode(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """The mode a scaler with an optional `numeric_mode` field fits in
    (MaxAbsScaler, RobustScaler): the process default when the field is None
    or absent (an instance pickled before the parameter existed), else the
    validated word, answered as StandardScaler's is. Once per fit, in no loop;
    the None path makes the one default read the fit made before."""
    var nk = scaler_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        return py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    return _answered_mode(mode)


def _features(fields: PythonObject) raises -> Int:
    var nk = scaler_keys()
    return read_int(py_item(fields, nk[].k_n_features_in_), builtin_types(),
                    "TypeError: StandardScaler n_features_in_ must remain a native integer")


def _fitted(fields: PythonObject) raises -> Bool:
    var nk = scaler_keys()
    return py_contains(fields, nk[].k_scale_) and py_contains(fields, nk[].k_numeric_mode_)


def _write_back(source: PythonObject, values: PythonObject, output: PythonObject, copy: Bool, context: PythonObject) raises -> PythonObject:
    return _write_back(source, values, output, copy, context, PythonObject(None))


def _write_back(source: PythonObject, values: PythonObject, output: PythonObject, copy: Bool, context: PythonObject,
                snapshot: PythonObject) raises -> PythonObject:
    if snapshot is not None:
        return scaler_snapshot_write_back(snapshot, output, copy)
    if copy or native_pandas_exact(source):
        return output
    var b = builtin_types()
    if py_type(source) is b[].t_list or py_type(source) is b[].t_tuple or py_type(source) is b[].t_range:
        return output
    var view = PythonObject(None)
    if classical_is_array(source,context):
        if String(source.dtype) != "<f4" or not classical_c_order(source,context) or Bool(py=source._readonly):
            return output
        view = source._mv
    else:
        # The source was admitted before _input. memoryview's C constructor
        # handles only the supported ordinary native buffer interfaces here.
        try:
            var exporter = native_torch_numpy(source) if _ordinary_torch(py_type(source),context) else source
            view = py_call(b[].t_memoryview,exporter)
        except:
            return output
        if Bool(py=view.readonly) or not Bool(py=view.c_contiguous):
            return output
        var format = String(view.format)
        if Int(py=view.itemsize) != 4 or (format != "f" and format != "<f" and format != "=f" and format != "@f"):
            return output
    var dest = py_call(view.cast,"B")
    var payload = py_call(output._mv.cast,"B")
    py_setitem(dest,py_call(b[].t_slice,PythonObject(None)),payload)
    # `values` is borrowed from the caller and remains live through this call.
    return source


def _statistic(value: PythonObject, d: Int, name: String, context: PythonObject) raises -> PythonObject:
    # A fitted statistic the fit published is an exact Array (our own class,
    # slot fields only): its admission is a no-op, so the per-transform
    # admission (module checks per statistic) runs only for anything else.
    if not classical_is_array(value, context):
        classical_admit_value(value,context)
        raise Error("StandardScaler " + name + " must remain a finite contiguous Float32 feature vector")
    if String(value.dtype) != "<f4" or Int(py=value.ndim) != 1 or Int(py=value.size) != d or not classical_c_order(value, context):
        raise Error("StandardScaler " + name + " must remain a finite contiguous Float32 feature vector")
    return value
