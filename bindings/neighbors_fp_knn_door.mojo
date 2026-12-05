# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The k-NN estimators on the fingerprint metrics (lane chem-graph-2,
2026-11-29): `NearestNeighbors`, `KNeighborsClassifier` and
`KNeighborsRegressor` with metric='tanimoto' (alias 'jaccard') on bit-packed
integer words or boolean rows, or metric='minmax' on non-negative counts.

THE ROUTE COSTS THE OLDER METRICS NOTHING:
  * resolution: `knn_resolve_metric` (bindings/neighbors_knn_native_door.mojo)
    asks `fp_knn_metric_code` only where `knn_metric_code` returned -1, the
    refusal path of every older name; the codes (neighbors/fp_run.mojo
    KNN_DIST_FP_*) are outside every cuVS DistanceType, and no neighbors-table
    entry ever receives them.
  * fit: `_nn_fit` tests the resolved code once per fit, after the refusals
    and the release it always ran, and hands a fingerprint fit here
    (`knn_fp_fit`) BEFORE the float32 admission of the older metrics, so the
    caller's integer words are never cast. The fit stores the admitted rows
    in `_fp_index` and leaves `_index` None.
  * queries: a model fitted on an older metric always holds `_index`, so the
    queries reach this module only from the branches where the older code
    raised "call fit before ..." (`neighbor_kneighbors`, `_classify`,
    `_reg_predict`, `_knn_fold`).

UNPACK / RUN / PACK: the rows are admitted by
bindings/fingerprint_input_unpack.mojo (the caller's words borrowed, a bool
copied to 0/1 bytes, MinMax counts as float32); RUN is neighbors/fp_run.mojo
(`fp_admit_run` at fit, `fp_knn_fitted_run` per query: the x_neighbors
fingerprint operations, the same bits on every column); PACK is the output
arrays. The two estimators' predict (lane L4c, wave 6) runs on their member
state's fingerprint route (core/neighbors_member.mojo `_door_fp_query`: the
same search, then the neighbors table's vote on given neighbours, the
reference-sharded predict's vote), with this file's admission (`_fp_k`,
`_fp_query`) and report (`_fp_report`) called from
bindings/neighbors_knn_native_door.mojo `_fp_classify` / `_fp_regress`.

Not here (refused where they read `_index`, with their existing wording):
save/load (the archive schema needs `_index`) and the parallel shard
wrappers. The fitted rows are uploaded per query (no resident device copy).
"""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem
from bindings.family_common_pack import family_call, family_array
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.lof_provider_unpack import LofConnection
from bindings.fingerprint_input_unpack import FpInput, fp_input
from providers.python.estimator_binding_pyapi_door import estimator_arguments
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from neighbors.radius_run import radius_widen_run
from neighbors.fp_run import (
    FpRows, fp_knn_metric_word, fp_admit_run, fp_fitted_width_check, fp_neighbors_check, fp_knn_fitted_run,
)
from x_neighbors.fp_items import FP_MINMAX


def knn_fp_fitted(fields: PythonObject) raises -> Bool:
    """True when the instance holds a fingerprint fit (`knn_fp_fit`). Read
    only on the branches where `_index` is None."""
    return py_get(fields, "_fp_index") is not None


def _fp_xn_binding(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The x_neighbors binding of the estimator's device and numeric mode,
    admitted as every x_neighbors operation takes it (the k-NN fit's
    `_knn_xn`). A query door's context carries the family owners' shared
    context, under which the fit resolved the same route."""
    var family = py_get(context, "neighbor_query_family_context")
    var scope = context if family is None else family
    var admitted = xn_admit_arguments(
        estimator_arguments(model, "_mojolearn_x_neighbors", Python.tuple(PythonObject(None)), scope), scope)
    var selected = admitted[0]
    return selected


def knn_fp_fit(model: PythonObject, x_source: PythonObject, code: Int, context: PythonObject) raises:
    """`fit(X)` under a fingerprint metric (`code`, neighbors/fp_run.mojo
    KNN_DIST_FP_*): the rows admitted once and held as `_fp_index` (the
    caller's words by reference when they need no conversion, as the older
    metrics hold a float32 X), the MinMax counts checked once here, `_index`
    None. The caller (`_nn_fit`) has run the refusals and released the last
    fit's device index."""
    var fields = py_fields(model)
    var cls_name = String(py_type(model).__name__)
    var metric = fp_knn_metric_word(code)
    var x = fp_input(x_source, metric, cls_name, "X", context)
    if metric == FP_MINMAX:
        var connection = LofConnection(_fp_xn_binding(model, context))
        var rows = FpRows(x.buf.addr, x.buf.addr, x.rows, x.rows, x.width, metric)
        with GILReleased(Python()):
            fp_admit_run(connection.driver, rows, cls_name)
        _ = connection^
    var columns = x.buf.shape[1]
    py_setitem(fields, "_index", PythonObject(None))
    py_setitem(fields, "_fp_index", x.buf.keep)
    py_setitem(fields, "_fp_metric", PythonObject(metric))
    py_setitem(fields, "_fp_width", PythonObject(x.width))
    py_setitem(fields, "n_samples_fit_", PythonObject(x.rows))
    py_setitem(fields, "n_features_in_", PythonObject(columns))
    _ = x^


struct _FpQuery(Movable):
    """One query's admitted rows against the fitted ones, as the typed rows
    of neighbors/fp_run.mojo; `index` keeps the fitted array alive."""
    var q: FpInput
    var index: PythonObject
    var rows: FpRows

    def __init__(out self, var q: FpInput, index: PythonObject, rows: FpRows):
        self.q = q^
        self.index = index
        self.rows = rows.copy()


def _fp_query(model: PythonObject, fields: PythonObject, source: PythonObject, cls_name: String,
              context: PythonObject) raises -> _FpQuery:
    """UNPACK of a query: the rows in the fitted metric's form, their width
    against the fitted one."""
    host_inference_scalar(py_get(fields, "_fp_metric"), context)
    host_inference_scalar(py_get(fields, "_fp_width"), context)
    var metric = Int(py=py_get(fields, "_fp_metric"))
    var index = py_get(fields, "_fp_index")
    # the fitted rows are this fit's own Array (`knn_fp_fit`); a replaced attribute is refused before its
    # address is read (the older metrics admit `_index` in `_admit_knn_state`)
    classical_admit_value(index, context)
    if not classical_is_array(index, context):
        raise Error("TypeError: fitted fingerprint rows require native array storage; call fit again")
    var q = fp_input(source, metric, cls_name, "X", context)
    fp_fitted_width_check(cls_name, q.width, Int(py=py_get(fields, "_fp_width")), metric)
    var rows = FpRows(q.buf.addr, Int(py=classical_address(index)), q.rows,
                      Int(py=py_get(fields, "n_samples_fit_")), q.width, metric)
    return _FpQuery(q^, index, rows)


def _fp_report(fields: PythonObject) raises:
    """`used_query_tile_` is None after a fingerprint search (no query tile),
    as after a ball cover search; set in the resident holder, never in
    `__dict__`."""
    var holder = py_get(fields, "_resident_holder")
    if holder is not None and py_type(holder) is builtin_types()[].t_dict:
        py_setitem(holder, "used_query_tile_", PythonObject(None))


def _fp_k(model: PythonObject, fields: PythonObject, k_arg: PythonObject, cls_name: String) raises -> Int:
    """n_neighbors (the argument, else the constructor's) as an int, in
    [1, n_samples_fit_] (scikit-learn's refusals)."""
    var k_obj = py_get(fields, "n_neighbors") if k_arg is None else k_arg
    if py_type(k_obj) is builtin_types()[].t_bool:
        raise Error("TypeError: n_neighbors must be an int")
    # operator.index: an int or a NumPy integer, a TypeError for anything else
    var k = Int(py=family_call(native_loaded_module("operator").index, k_obj))
    fp_neighbors_check(cls_name, k, Int(py=py_get(fields, "n_samples_fit_")))
    return k


def knn_fp_kneighbors(model: PythonObject, source: PythonObject, k_arg: PythonObject, distance_arg: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """`kneighbors(X, n_neighbors, return_distance)` on a fingerprint fit:
    distances ascending, the lower index on a tie, int64 indices (as the
    older metrics return them)."""
    # UNPACK
    var fields = py_fields(model)
    var cls_name = String(py_type(model).__name__)
    var k = _fp_k(model, fields, k_arg, cls_name)
    host_inference_scalar(distance_arg, context, True)
    var return_distance = Bool(py=distance_arg)
    var query = _fp_query(model, fields, source, cls_name, context)
    var nq = query.rows.n
    var dist = family_array(Python.tuple(nq, k), "<f4", context)
    var idx = family_array(Python.tuple(nq, k), "<i4", context)
    var wide = family_array(Python.tuple(nq, k), "<i8", context)
    var dist_address = Int(py=classical_address(dist))
    var idx_address = Int(py=classical_address(idx))
    var wide_address = Int(py=classical_address(wide))
    var connection = LofConnection(_fp_xn_binding(model, context))
    # RUN
    with GILReleased(Python()):
        fp_knn_fitted_run(connection.driver, query.rows, dist_address, idx_address, k, cls_name)
        radius_widen_run(idx_address, wide_address, nq * k)
    _ = connection^
    _ = query^  # keep the admitted rows and the fitted array alive through the native calls above
    _ = idx
    # PACK
    _fp_report(fields)
    if return_distance:
        return Python.tuple(dist, wide)
    return wide


# `_fp_neighbors`, `knn_fp_classify` and `knn_fp_regress` moved (lane L4c, wave 6): their UNPACK and PACK to
# bindings/neighbors_knn_native_door.mojo `_fp_classify` / `_fp_regress`, their RUN (the fingerprint search and
# the vote on given neighbours) to core/neighbors_member.mojo `_door_fp_query` (THE FINGERPRINT ROUTE of the
# k-NN member state). Recoverable at 5cbd5440eb.
