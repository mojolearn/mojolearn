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
fingerprint operations, the same bits on every column) and, for the two
estimators, the neighbors table's vote on given neighbours
(`knn_vote_classify_run` / `knn_vote_regress_run`, the reference-sharded
predict's vote, so the vote rule and weights are the older metrics' own);
PACK is the output arrays and the class-set check.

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
from bindings.classical_labels_door import labels_reshape
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.lof_provider_unpack import LofConnection
from bindings.fingerprint_input_unpack import FpInput, fp_input
from bindings.parallel_neighbor_worker_run import neighbor_class_sets_admit
from providers.python.estimator_binding_pyapi_door import estimator_arguments
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from core.native_descriptor_abi import NativeDescriptorCall
from neighbors.neighbors_knn_run import knn_vote_classify_run, knn_vote_regress_run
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
    if holder is not None and py_type(holder) is native_loaded_module("builtins").dict:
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


def _fp_neighbors(model: PythonObject, fields: PythonObject, x_source: PythonObject, cls_name: String,
                  connection: LofConnection, context: PythonObject, mut nq: Int, mut k: Int) raises -> PythonObject:
    """The constructor's n_neighbors nearest fitted rows of every query, as
    `(distances float32, ids int32)` for the vote; `nq` and `k` receive the
    shape."""
    k = _fp_k(model, fields, PythonObject(None), cls_name)
    var query = _fp_query(model, fields, x_source, cls_name, context)
    nq = query.rows.n
    var dist = family_array(Python.tuple(nq, k), "<f4", context)
    var idx = family_array(Python.tuple(nq, k), "<i4", context)
    var dist_address = Int(py=classical_address(dist))
    var idx_address = Int(py=classical_address(idx))
    var kk = k
    with GILReleased(Python()):
        fp_knn_fitted_run(connection.driver, query.rows, dist_address, idx_address, kk, cls_name)
    _ = query^
    return Python.tuple(dist, idx)


def knn_fp_classify(model: PythonObject, fields: PythonObject, entry: NativeDescriptorCall, weights: Int,
                    x_source: PythonObject, want_proba: Bool, context: PythonObject) raises -> PythonObject:
    """`KNeighborsClassifier._predict(X, want_proba)` on a fingerprint fit:
    `(labels, proba, n_classes)` as the older metrics' `_classify_on` returns
    them; the neighbours from the fingerprint search, the vote the neighbors
    table's (`weights` the resolved vote weights code)."""
    # UNPACK
    var cls_name = String(py_type(model).__name__)
    var y_cols = py_get(fields, "_y_cols")
    var n_out = Int(py=y_cols.shape[0])
    var classes_list = py_get(fields, "_classes_list")
    var n_classes = Python.list()
    var class_counts = List[Int]()
    var fitted = List[Int]()
    var total = 0
    for i in range(len(classes_list)):  # driver-loop: over class counts per output column
        var count = len(classes_list[i])
        total += count
        class_counts.append(count)
        _ = py_call(n_classes.append, PythonObject(count))
        for j in range(count):  # driver-loop: over the fitted class ids of one output (class metadata)
            fitted.append(Int(py=classes_list[i][j]))
    var connection = LofConnection(_fp_xn_binding(model, context))
    var nq = 0
    var k = 0
    var found = _fp_neighbors(model, fields, x_source, cls_name, connection, context, nq, k)
    var dist = found[0]
    var idx = found[1]
    var labels = family_array(Python.tuple(nq, n_out), "<i4", context)
    var proba = family_array(Python.tuple(max(nq * total, 1)), "<f4", context)
    var uniq = family_array(Python.tuple(max(total, 1)), "<i4", context)
    var n_fit = Int(py=py_get(fields, "n_samples_fit_"))
    var dist_address = Int(py=classical_address(dist))
    var idx_address = Int(py=classical_address(idx))
    var y_address = Int(py=classical_address(y_cols))
    var labels_address = Int(py=classical_address(labels))
    var proba_address = Int(py=classical_address(proba))
    var uniq_address = Int(py=classical_address(uniq))
    # RUN
    with GILReleased(Python()):
        knn_vote_classify_run(entry, dist_address, idx_address, y_address, labels_address, proba_address,
                              uniq_address, n_fit, nq, k, want_proba, class_counts, weights)
    _ = connection^
    _ = class_counts^
    _ = dist
    _ = idx
    _ = y_cols
    # PACK: POLICY 7's class-set check (the vote kernel's class set is the fitted one)
    neighbor_class_sets_admit(uniq_address, fitted)
    _ = uniq
    _fp_report(fields)
    return Python.tuple(labels, proba, n_classes)


def knn_fp_regress(model: PythonObject, fields: PythonObject, entry: NativeDescriptorCall, weights: Int,
                   x_source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`KNeighborsRegressor.predict(X)` on a fingerprint fit: the (weighted)
    mean target of the neighbours, float32, shaped as the older metrics'
    `_reg_predict_on` returns it."""
    var cls_name = String(py_type(model).__name__)
    var y_cols = py_get(fields, "_y_cols")
    var n_out = Int(py=y_cols.shape[0])
    var connection = LofConnection(_fp_xn_binding(model, context))
    var nq = 0
    var k = 0
    var found = _fp_neighbors(model, fields, x_source, cls_name, connection, context, nq, k)
    var dist = found[0]
    var idx = found[1]
    var out = family_array(Python.tuple(nq, n_out), "<f4", context)
    var n_fit = Int(py=py_get(fields, "n_samples_fit_"))
    var dist_address = Int(py=classical_address(dist))
    var idx_address = Int(py=classical_address(idx))
    var y_address = Int(py=classical_address(y_cols))
    var out_address = Int(py=classical_address(out))
    with GILReleased(Python()):
        knn_vote_regress_run(entry, dist_address, idx_address, y_address, out_address, n_fit, nq, k, n_out, weights)
    _ = connection^
    _ = dist
    _ = idx
    _ = y_cols
    _fp_report(fields)
    if Bool(py=py_get(fields, "outputs_2d_")):
        return out
    return labels_reshape(out, Python.tuple(nq), context)
