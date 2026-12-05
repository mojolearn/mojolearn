# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One native call per public fingerprint function (lane chem-graph-1,
2026-11-29): tanimoto_similarity, minmax_similarity, fingerprint_distances
(`family_xn_fp_pairs`), fingerprint_kneighbors (`family_xn_fp_kneighbors`)
and fingerprint_radius_neighbors_graph (`family_xn_fp_radius`).

The operations reach this door from `bindings/neighbors_native_pack.mojo
neighbors_operation` after every older neighbors prefix, so no older
operation tests a fingerprint name. The family door resolves no binding for
them (`bindings/native_operation_codes.mojo family_route`: no prefix of
theirs takes one): args[0] is the call's numeric_mode, and the binding is
selected here once, after the call's `device` is admitted, exactly as
shared_neighbors_graph selects its own.
"""
from std.python import Python, PythonObject
from std.memory import unsafe_memcpy
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import family_isinstance, family_str
from bindings.family_common_pack import family_call, family_array
from bindings.admitted_input_unpack import AdmittedBuf
from bindings.lof_provider_unpack import LofConnection
from bindings.neighbors_graph_native_door import (
    _b, _truth, _float, _addr, csr_graph_record, _CC_HAS_GPU, _CC_HAS_CPU,
)
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import function_device_default
from neighbors.fp_run import (
    FpRows, FpRadiusOutcome, fp_metric_word, fp_shape_check, fp_width_check, fp_neighbors_check, fp_pairs_run,
    fp_knn_run, fp_radius_run,
)
from neighbors.radius_run import radius_widen_run
from x_neighbors.fp_items import FP_MINMAX
from bindings.fingerprint_input_unpack import FpInput, fp_input


def _fp_alias(x: FpInput) -> FpInput:
    """X again as the index rows when the caller passed no Y: the same
    address (no second admission; x keeps the buffer and its pin alive)."""
    return FpInput(AdmittedBuf(x.buf.keep, x.buf.addr, x.buf.shape.copy()), x.rows, x.width)


def _fp_metric(value: PythonObject, caller: String) raises -> Int:
    """The metric word of the public `metric` argument (a string)."""
    if not family_isinstance(value, _b().str):
        raise Error("TypeError: " + caller + ": metric must be a string, got " + String(py_type(value).__name__))
    return fp_metric_word(family_str(family_call(value.lower)), caller)


def _fp_rows(x: FpInput, y: FpInput, metric: Int, caller: String) raises -> FpRows:
    fp_width_check(caller, x.width, y.width)
    return FpRows(x.buf.addr, y.buf.addr, x.rows, y.rows, x.width, metric)


def _fp_pairs(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`tanimoto_similarity` / `minmax_similarity` / `fingerprint_distances`:
    args = (binding, X, Y, metric, distance, device, caller name)."""
    # UNPACK
    classical_connect_numpy(context)
    var caller = String(args[6])
    var metric = _fp_metric(args[3], caller)
    var dist = _truth(args[4])
    var x = fp_input(args[1], metric, caller, "X", context)
    var has_y = args[2] is not None
    var y = fp_input(args[2], metric, caller, "Y", context) if has_y else _fp_alias(x)
    var rows = _fp_rows(x, y, metric, caller)
    var res = family_array(Python.tuple(rows.n, rows.m), "<f4", context)
    var connection = LofConnection(args[0])
    var res_addr = _addr(res)  # read while the GIL is held; the released region below touches no Python object
    # RUN
    try:
        with GILReleased(Python()):
            fp_pairs_run(connection.driver, rows, res_addr, dist, caller)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = res
        _ = x
        _ = y
        _ = connection
        raise released_error^
    _ = connection
    _ = x^  # keep the admitted rows alive through the native call above
    _ = y^
    # PACK
    return res


def _fp_kneighbors(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`fingerprint_kneighbors`: args = (binding, X, Y, n_neighbors, metric,
    return_distance, device). Without Y the rows of X are the index and each
    row is left out of its own list (sklearn's `kneighbors()`)."""
    # UNPACK
    classical_connect_numpy(context)
    var caller = String("fingerprint_kneighbors")
    var metric = _fp_metric(args[4], caller)
    if family_isinstance(args[3], _b().bool):
        raise Error("TypeError: " + caller + ": n_neighbors does not take bool value, enter integer value")
    # operator.index: an int or a NumPy integer, a TypeError for anything else (a float included)
    var k = Int(py=family_call(native_loaded_module("operator").index, args[3]))
    var x = fp_input(args[1], metric, caller, "X", context)
    var has_y = args[2] is not None
    var y = fp_input(args[2], metric, caller, "Y", context) if has_y else _fp_alias(x)
    var rows = _fp_rows(x, y, metric, caller)
    fp_neighbors_check(caller, k, rows.m if has_y else rows.m - 1)
    var dist = family_array(Python.tuple(rows.n, k), "<f4", context)
    var idx = family_array(Python.tuple(rows.n, k), "<i4", context)
    # lane chem-graph-2: the public indices are int64, as NearestNeighbors.kneighbors
    # returns them (python/mojolearn/neighbors.py); the kernels write int32 words.
    var wide = family_array(Python.tuple(rows.n, k), "<i8", context)
    var connection = LofConnection(args[0])
    var dist_addr = _addr(dist)  # read while the GIL is held
    var idx_addr = _addr(idx)
    var wide_addr = _addr(wide)
    # RUN
    try:
        with GILReleased(Python()):
            fp_knn_run(connection.driver, rows, dist_addr, idx_addr, k, not has_y, caller)
            radius_widen_run(idx_addr, wide_addr, rows.n * k)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = y
        _ = idx
        _ = wide
        _ = dist
        _ = connection
        raise released_error^
    _ = connection
    _ = x^  # keep the admitted rows alive through the native call above
    _ = y^
    _ = idx
    # PACK
    if _truth(args[5]):
        return Python.tuple(dist, wide)
    return wide


def _fp_radius(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`fingerprint_radius_neighbors_graph`: args = (binding, X, Y, radius,
    metric, device). Without Y each row of X is left out of its own row."""
    # UNPACK
    classical_connect_numpy(context)
    var caller = String("fingerprint_radius_neighbors_graph")
    var metric = _fp_metric(args[4], caller)
    var radius = _float(args[3])
    var x = fp_input(args[1], metric, caller, "X", context)
    var has_y = args[2] is not None
    var y = fp_input(args[2], metric, caller, "Y", context) if has_y else _fp_alias(x)
    var rows = _fp_rows(x, y, metric, caller)
    var indptr = family_array(Python.tuple(rows.n + 1), "<i4", context)
    var connection = LofConnection(args[0])
    var outcome = FpRadiusOutcome()
    var indptr_addr = _addr(indptr)  # read while the GIL is held
    # RUN
    try:
        with GILReleased(Python()):
            outcome = fp_radius_run(connection.driver, rows, indptr_addr, radius, not has_y, caller)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = indptr
        _ = x
        _ = y
        _ = connection
        _ = radius
        raise released_error^
    _ = connection
    _ = radius
    _ = x^  # keep the admitted rows alive through the native call above
    _ = y^
    # PACK
    var nnz = outcome.nnz
    var data = family_array(Python.tuple(nnz), "<f4", context)
    var indices = family_array(Python.tuple(nnz), "<i4", context)
    if nnz > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=_addr(data)),
                      src=outcome.data.unsafe_ptr(), count=nnz)
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(indices)),
                      src=outcome.indices.unsafe_ptr(), count=nnz)
    var n_cols = rows.m
    _ = outcome^
    return csr_graph_record(data, indices, indptr, rows.n, n_cols)


def _fp_binding(args: PythonObject, at: Int, name: String, context: PythonObject) raises -> PythonObject:
    """The arguments with the x_neighbors binding the call's `device`
    (args[at]) and numeric mode (args[0]) select in place of args[0], as
    shared_neighbors_graph selects it; then the binding admission every
    x_neighbors operation takes (`xn_admit_arguments`)."""
    var device = function_device_default()
    if args[at] is not None:
        device = function_device_admit(args[at], name, _CC_HAS_GPU, _CC_HAS_CPU, context, _b())
    var chosen = Python.list(estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context))
    for i in range(1, len(args)):  # driver-loop: over fixed public function arguments
        _ = py_call(chosen.append, args[i])
    return xn_admit_arguments(chosen, context)


def fingerprint_operation(model: PythonObject, operation: String, args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """The `family_xn_fp_*` operations. pairs: (numeric_mode, X, Y, metric,
    distance, device, public name); kneighbors: (numeric_mode, X, Y,
    n_neighbors, metric, return_distance, device); radius: (numeric_mode, X,
    Y, radius, metric, device)."""
    _ = model
    if operation == "family_xn_fp_pairs":
        return _fp_pairs(_fp_binding(args, 5, String(args[6]), context), context)
    if operation == "family_xn_fp_kneighbors":
        return _fp_kneighbors(_fp_binding(args, 6, "fingerprint_kneighbors", context), context)
    if operation == "family_xn_fp_radius":
        return _fp_radius(_fp_binding(args, 5, "fingerprint_radius_neighbors_graph", context), context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)
