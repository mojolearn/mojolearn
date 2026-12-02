# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The radius-neighbours estimators scikit-learn users expect (lane
radius-est-1, 2026-11-29): `NearestNeighbors.radius_neighbors` /
`radius_neighbors_graph`, `RadiusNeighborsClassifier` and
`RadiusNeighborsRegressor` (their `radius_neighbors`, `radius_neighbors_graph`,
`predict`, `predict_proba`, `score`), all on the EXISTING radius search: the
random ball cover of the Minkowski family and the brute force of the
fingerprint metrics, reached through `radius_query_csr`
(bindings/parallel_neighbor_worker_door.mojo, the body of RadiusNeighbors'
`_radius`). There is no second search.

UNPACK / RUN / PACK:
  * fit (`family_xn_rn_clf_fit`, `family_xn_rn_reg_fit`, from
    bindings/neighbors_native_pack.mojo after every older prefix): the
    settings RadiusNeighbors' fit reads, scikit-learn's algorithm names and
    metric_params admitted, then RadiusNeighbors' own fit
    (`radius_fit_settings`), then the k-NN classes' label / target step
    (`knn_clf_targets` / `knn_reg_targets`) and, for the classifier, the
    fit-time tables every predict reads (`_y_codes`: each row's class index
    per output; `_class_values`; the outlier words). Hoisted to fit so no
    predict relabels anything.
  * queries (`rn_*` of bindings/neighbor_query_native_door.mojo, tested
    after every older query): one radius search (`radius_query_csr`), then
    RUN on the CSR: the neighbors table's NB_OP_RADIUS_CLASSIFY /
    NB_OP_RADIUS_REGRESS (neighbors/radius_vote.mojo, every query row in
    one launch on the device, across every core on the host column), or
    the `X=None` compaction (each point left out of its own row, as
    scikit-learn does), with the GIL released; PACK is the arrays, the
    object arrays of rows, the CSR record, the refusal and the warnings.
The existing RadiusNeighbors queries are not routed here and pay nothing.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_arrays_door import classical_address
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_call, family_call_kw, family_array, family_field
from bindings.family_common_unpack import family_repr, family_is_str, family_isinstance
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.classical_labels_door import (
    labels_cast, labels_reshape, classical_decode_labels, classical_accuracy, classical_encode_words,
)
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.admitted_family_door import admit_family
from bindings.classical_warnings_unpack import classical_warning
from bindings.metrics_native_support_door import metric_warning_location
from bindings.mcls_cluster_door import mcls_score_r2
from bindings.neighbors_graph_native_door import csr_graph_record
from bindings.neighbors_metric_refusals_door import host_archive_rbc_metric_object
from bindings.parallel_neighbor_worker_door import radius_query_csr, neighbor_radius_rows, _flag
from bindings.neighbors_knn_native_door import (
    knn_clf_targets, knn_reg_targets, knn_resolve_weights, knn_ops_key, knn_index_scan_due, knn_index_scan_done,
    _reduce, _class_name,
)
from providers.python.radius_public_lifecycle_pyapi_door import radius_settings, radius_fit_settings
from providers.python.estimator_binding_pyapi_door import estimator_binding
from core.neighbors_entry_table import neighbors_ops_entry
from core.admitted_refusals import admitted_finite_refuse
from neighbors.neighbors_knn_run import KNN_CODE_I32, KNN_REDUCE_MIN, knn_finite_status, knn_copy_proba_block
from neighbors.radius_vote import (
    RnVoteRequest, nb_radius_classify_call, nb_radius_regress_call, radius_compact_count_run, radius_compact_run,
    rn_most_frequent_code,
)


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


# ------------------------------------------------------------------ fit


def _rn_settings(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """RadiusNeighbors' settings with scikit-learn's own: `algorithm` any of
    'auto', 'ball_tree', 'kd_tree', 'brute' (and Mojolearn's 'rbc') runs the
    one exact search (the ball cover; brute force under the fingerprint
    metrics) and every name returns the same neighbours; `metric_params`
    None or empty (no metric here takes extra keywords; Minkowski's `p` is
    the `p` parameter); `weights` 'uniform', 'distance' or None, a callable
    refused by name; `leaf_size` and `n_jobs` are read by nothing."""
    var b = _b()
    var fields = py_fields(model)
    var name = _class_name(model)
    var settings = radius_settings(model, context)
    var algorithm = settings["algorithm"]
    var known = False
    if py_type(algorithm) is b.str:
        var text = String(algorithm)
        known = text == "auto" or text == "ball_tree" or text == "kd_tree" or text == "brute" or text == "rbc"
    if not known:
        raise Error("ValueError: mojolearn " + name + ": algorithm=" + family_repr(algorithm)
                    + " is not one of 'auto', 'ball_tree', 'kd_tree', 'brute'")
    py_setitem(settings, "algorithm", PythonObject("auto"))
    var params = py_get(fields, "metric_params")
    if params is not None:
        if py_type(params) is not b.dict:
            raise Error("TypeError: mojolearn " + name + ": metric_params must be a dict or None, got "
                        + family_repr(params))
        if len(params) != 0:
            raise Error("ValueError: mojolearn " + name + ": metric_params=" + family_repr(params)
                        + " is refused: no metric here takes extra keywords; pass Minkowski's exponent as p")
    _ = knn_resolve_weights(name, py_get(fields, "weights"))
    return settings


def _effective_metric(fields: PythonObject) raises:
    """scikit-learn's `effective_metric_` / `effective_metric_params_`:
    'minkowski' (or 'lp') at p = 1 or 2 is 'manhattan' / 'euclidean' with no
    parameters, at any other p 'minkowski' with `{'p': p}`."""
    var b = _b()
    var metric = fields["metric"]
    var params = Python.dict()
    var effective = metric
    if py_type(metric) is b.str:
        var text = String(py=py_call(metric.lower))
        if text == "minkowski" or text == "lp":
            var p = Float64(py=py_call(b.float, fields["p"]))
            if p == 1.0:
                effective = PythonObject("manhattan")
            elif p == 2.0:
                effective = PythonObject("euclidean")
            else:
                effective = PythonObject("minkowski")
                py_setitem(params, "p", fields["p"])
    py_setitem(fields, "effective_metric_", effective)
    py_setitem(fields, "effective_metric_params_", params)


def _same_kind(label: PythonObject, classes: PythonObject, text_labels: Bool) raises -> Bool:
    """scikit-learn's `np.append(classes, label).dtype == classes.dtype`
    for the two label kinds fit admits: str with str classes, an integer
    (not a bool, not a float) with integer classes."""
    var b = _b()
    _ = classes
    if text_labels:
        return family_is_str(label)
    if py_type(label) is b.bool:
        return False
    if py_type(label) is b.int:
        return True
    try:
        _ = py_call(native_loaded_module("operator").index, label)
        return not family_is_str(label)
    except:
        return False


def _outlier_tables(model: PythonObject, context: PythonObject) raises:
    """`fit`'s `outlier_label_` (scikit-learn's rules and refusals) and the
    words every predict reads: per output the outlier's class column (-1:
    not a class) and its int32 label value (the str classes' code one past
    the classes when the label is not one of them)."""
    var b = _b()
    var fields = py_fields(model)
    var classes_list = fields["_classes_list"]
    var names = py_get(fields, "_label_names")
    var text_labels = names is not None
    var n_out = len(classes_list)
    var n = Int(py=fields["n_samples_fit_"])
    var codes = fields["_y_codes"]
    var setting = py_get(fields, "outlier_label")
    var labels = Python.list()
    var has = setting is not None
    if setting is None:
        pass
    elif family_is_str(setting) and String(setting) == "most_frequent":
        for j in range(n_out):  # driver-loop: over the model's outputs (a few)
            var shown = names if text_labels else classes_list[j]
            var k = rn_most_frequent_code(Int(py=classical_address(codes)) + 4 * j * n, n, len(shown))
            _ = py_call(labels.append, shown[k])
    else:
        var array_like = (py_type(setting) is b.list or py_type(setting) is b.tuple
                          or py_type(setting) is py_get(context, "ndarray"))
        if array_like:
            if len(setting) != n_out:
                raise Error("ValueError: The length of outlier_label: " + family_repr(setting)
                            + " is inconsistent with the output length: " + String(n_out))
            for j in range(n_out):  # driver-loop: over the model's outputs (a few)
                _ = py_call(labels.append, setting[j])
        else:
            for j in range(n_out):  # driver-loop: over the model's outputs (a few)
                _ = py_call(labels.append, setting)
    var columns = Python.list()
    var values = family_array(Python.tuple(max(n_out, 1)), "<i4", context)
    var vp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(values)))
    var ndarray = py_get(context, "ndarray")  # lane loop-calls: resolved once before the loop (was one lookup per iteration)
    for j in range(n_out):  # driver-loop: over the model's outputs (a few)
        var classes = names if text_labels else classes_list[j]
        var column = -1
        var value = Int32(0)
        if has:
            var label = labels[j]
            if (py_type(label) is b.list or py_type(label) is b.tuple
                    or py_type(label) is ndarray):
                raise Error("TypeError: The outlier_label of classes " + family_repr(classes)
                            + " is supposed to be a scalar, got " + family_repr(label) + ".")
            if not _same_kind(label, classes, text_labels):
                raise Error("TypeError: The dtype of outlier_label " + family_repr(label)
                            + " is inconsistent with classes " + family_repr(classes) + " in y.")
            for c in range(len(classes)):  # driver-loop: over the classes (classes-sized)
                if Bool(py=py_call(native_loaded_module("operator").eq, classes[c], label)):
                    column = c
                    break
            if text_labels:
                value = Int32(column if column >= 0 else len(classes))
            else:
                var number = Int(py=py_call(native_loaded_module("operator").index, label))
                if number < -2147483648 or number > 2147483647:
                    raise Error("ValueError: mojolearn RadiusNeighborsClassifier: outlier_label "
                                + family_repr(label) + " does not fit the int32 labels")
                value = Int32(number)
        _ = py_call(columns.append, PythonObject(column))
        vp[j] = value
    _ = values
    py_setitem(fields, "outlier_label_", labels if has else PythonObject(None))
    py_setitem(fields, "_outlier_columns", columns)
    py_setitem(fields, "_outlier_values", values)


def _class_tables(model: PythonObject, context: PythonObject) raises:
    """The fit-time label tables: `_y_codes` (int32, n_outputs x n, each
    training row's index into its output's sorted classes, the native
    encoder's codes) and `_class_values` (int32, every output's class label
    values concatenated; the str classes' codes 0..n-1)."""
    var fields = py_fields(model)
    var y_cols = fields["_y_cols"]
    var n_out = Int(py=y_cols.shape[0])
    var n = Int(py=y_cols.shape[1])
    var scope = labels_scope(model, context)
    var codes = family_array(Python.tuple(n_out, n), "<i4", context)
    var base = Int(py=classical_address(y_cols))
    var dst = Int(py=classical_address(codes))
    var total = 0
    var classes_list = fields["_classes_list"]
    for j in range(n_out):  # driver-loop: over the model's outputs, one native encoding each
        var encoded = classical_encode_words(y_cols, base + 4 * j * n, n, "<i4", False, scope)
        if n > 0:
            labels_cast(Int(py=classical_address(encoded.codes)), "<i4", dst + 4 * j * n, "<i4", n, context)
        _ = encoded^
        total += len(classes_list[j])
    var values = family_array(Python.tuple(max(total, 1)), "<i4", context)
    var vp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(values)))
    var at = 0
    for j in range(n_out):  # driver-loop: over the model's outputs
        var classes = classes_list[j]
        for c in range(len(classes)):  # driver-loop: over the classes (classes-sized)
            vp[at] = Int32(Int(py=classes[c]))
            at += 1
    _ = y_cols
    py_setitem(fields, "_y_codes", codes)
    py_setitem(fields, "_class_values", values)


def _rn_fit(model: PythonObject, args: PythonObject, classify: Bool, context: PythonObject) raises -> PythonObject:
    """`fit(X, y)`; args = (None, X, y). A refused label step leaves no
    labels of an older fit beside the new index."""
    classical_connect_numpy(context)
    var settings = _rn_settings(model, context)
    var fields = py_fields(model)
    py_setitem(fields, "_y_cols", PythonObject(None))
    var result = radius_fit_settings(model, Python.tuple(args[1], PythonObject(None)), settings, context)
    _effective_metric(fields)
    if classify:
        knn_clf_targets(model, args, context)
        _class_tables(model, context)
        _outlier_tables(model, context)
    else:
        knn_reg_targets(model, args, context)
    return result


def radius_estimators_operation(model: PythonObject, operation: String, args: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    """The `family_xn_rn_*` operations (fit; the queries go through the
    neighbor query door)."""
    if operation == "family_xn_rn_clf_fit":
        return _rn_fit(model, args, True, context)
    if operation == "family_xn_rn_reg_fit":
        return _rn_fit(model, args, False, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


# ------------------------------------------------------------------ queries


def _csr(model: PythonObject, kind: String, source: PythonObject, radius: PythonObject, sort: Bool,
         binding: PythonObject, tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """The one radius search: `(row starts, ids int64, distances, True)`.
    A NearestNeighbors fit holds no ball-cover words: they are resolved here
    from its `metric` and `p` (the ball cover's refusals by name: it admits
    the true metrics only), and its index is scanned finite once (the k-NN
    queries' `knn_index_scan_due`)."""
    var fields = py_fields(model)
    var kwargs = Python.dict()
    var r = radius
    if r is None:
        r = py_get(fields, "radius", PythonObject(1.0))
    py_setitem(kwargs, "radius", r)
    py_setitem(kwargs, "return_distance", PythonObject(True))
    py_setitem(kwargs, "sort_results", PythonObject(sort))
    var words = PythonObject(None)
    var index = py_get(fields, "_index")
    if kind == "knn" and index is not None:
        var name = _class_name(model)
        words = host_archive_rbc_metric_object(name, family_field(fields, "metric"), family_field(fields, "p"), context)
        var key = PythonObject(None)
        if knn_index_scan_due(fields, index, key):
            admitted_finite_refuse(knn_finite_status(Int(py=classical_address(index)),
                                                     Int(py=index.shape[0]) * Int(py=index.shape[1])), name)
            _ = index^
            knn_index_scan_done(fields, key)
    return radius_query_csr(model, source, kwargs, binding, tables, context, words)


def _compact(triple: PythonObject, skip: Bool, wide: Bool, connectivity: Bool,
             context: PythonObject) raises -> PythonObject:
    """`(starts, ids, data)` of the CSR with each query's own id left out
    (`skip`) and the ids int64 (`wide`) or int32, the data the distances or
    1.0 (`connectivity`)."""
    var ptr = triple[0]
    var ids = triple[1]
    var dist = triple[2]
    var nq = Int(py=ptr.shape[0]) - 1
    var starts = family_array(Python.tuple(nq + 1), "<i4", context)
    var a_ptr = Int(py=classical_address(ptr))
    var a_ids = Int(py=classical_address(ids))
    var a_dist = Int(py=classical_address(dist))
    var a_starts = Int(py=classical_address(starts))
    var nnz = 0
    with GILReleased(Python()):
        nnz = radius_compact_count_run(a_ptr, a_ids, nq, skip, a_starts)
    var out_ids = family_array(Python.tuple(nnz), "<i8" if wide else "<i4", context)
    var out_data = family_array(Python.tuple(nnz), "<f4", context)
    var a_out_ids = Int(py=classical_address(out_ids))
    var a_out_data = Int(py=classical_address(out_data))
    with GILReleased(Python()):
        radius_compact_run(a_ptr, a_ids, a_dist, nq, skip, a_starts, a_out_ids, wide, a_out_data, connectivity)
    _ = ptr
    _ = ids
    _ = dist
    return Python.tuple(starts, out_ids, out_data)


def _object_rows(rows: PythonObject, context: PythonObject) raises -> PythonObject:
    """scikit-learn's `_to_object_array`: a 1-D NumPy object array holding
    one row array per query when NumPy is loaded; else the list."""
    var ndarray = py_get(context, "ndarray")
    if ndarray is None:
        return rows
    var keywords = Python.dict()
    py_setitem(keywords, "shape", Python.tuple(len(rows)))
    py_setitem(keywords, "dtype", _b().object)
    var result = family_call_kw(ndarray, keywords)
    for i in range(len(rows)):  # PACK loop, not a driver loop: one Python row object per query row (scikit-learn's ragged object-array contract; Python objects, so serial by nature)
        py_setitem(result, PythonObject(i), rows[i])
    return result


def _rn_neighbors(model: PythonObject, kind: String, args: PythonObject, binding: PythonObject,
                  tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """`radius_neighbors(X=None, radius=None, return_distance=True,
    sort_results=False)`."""
    var distances = _flag(args[2], "return_distance", context)
    var sort = _flag(args[3], "sort_results", context)
    if sort and not distances:
        raise Error("ValueError: return_distance must be True if sort_results is True.")
    var triple = _csr(model, kind, args[0], args[1], sort, binding, tables, context)
    var rows_of: PythonObject
    if args[0] is None:
        var compact = _compact(triple, True, True, False, context)
        rows_of = neighbor_radius_rows(Python.tuple(compact[0], compact[1], compact[2], PythonObject(distances)),
                                       context)
    else:
        rows_of = neighbor_radius_rows(Python.tuple(triple[0], triple[1], triple[2], PythonObject(distances)),
                                       context)
    if distances:
        return Python.tuple(_object_rows(rows_of[0], context), _object_rows(rows_of[1], context))
    return _object_rows(rows_of, context)


def _rn_graph(model: PythonObject, kind: String, args: PythonObject, binding: PythonObject,
              tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """`radius_neighbors_graph(X=None, radius=None, mode='connectivity',
    sort_results=False)`: the CSR record (`indptr`, `indices` int32, `data`
    float32, `shape`, `format == 'csr'`; no SciPy)."""
    var mode = args[2]
    var connectivity = False
    if family_is_str(mode) and String(mode) == "connectivity":
        connectivity = True
    elif not (family_is_str(mode) and String(mode) == "distance"):
        raise Error("ValueError: Unsupported mode, must be one of \"connectivity\", or \"distance\" but got "
                    + family_repr(mode) + " instead")
    var sort = _flag(args[3], "sort_results", context)
    var triple = _csr(model, kind, args[0], args[1], sort, binding, tables, context)
    var compact = _compact(triple, args[0] is None, False, connectivity, context)
    var nq = Int(py=compact[0].shape[0]) - 1
    var n_fit = Int(py=family_field(py_fields(model), "n_samples_fit_"))
    return csr_graph_record(compact[2], compact[1], compact[0], nq, n_fit)


def _empty_rows(counts: PythonObject, nq: Int, context: PythonObject) raises -> Bool:
    """Whether a query row kept no neighbour (one parallel minimum)."""
    if nq <= 0:
        return False
    var low = _reduce(Int(py=classical_address(counts)), KNN_CODE_I32, nq, KNN_REDUCE_MIN, context).i
    _ = counts
    return low == 0


def _empty_list(counts: PythonObject, nq: Int) raises -> String:
    """The refusal's list of rows with no neighbour (built only on the
    refusal path)."""
    var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(counts)))
    var text = String("array([")
    var first = True
    for i in range(nq):  # driver-loop: over the query rows, the refusal message only
        if cp[i] == 0:
            if not first:
                text += ", "
            text += String(i)
            first = False
    _ = counts
    return text + "])"


def _rn_classify(model: PythonObject, kind: String, source: PythonObject, want_proba: Bool, binding: PythonObject,
                 tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """`predict_proba(X)` (want_proba) or `predict(X)` of a
    RadiusNeighborsClassifier: one search, one vote."""
    var b = _b()
    var fields = py_fields(model)
    if py_get(fields, "_y_cols") is None or py_get(fields, "_y_codes") is None:
        # smoke3-lanes-tests (2026-11-30): select the active NotFittedError (scikit-learn's bridge when sklearn is
        # imported) before raising, as classical_require_fitted does; neighbor_query_c raises the context's active
        # class, which was still the plain mojolearn class, so check_estimators_unfitted failed
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: mojolearn RadiusNeighborsClassifier: call fit before predict")
    var triple = _csr(model, kind, source, PythonObject(None), False, binding, tables, context)
    var skip = source is None
    var nq = Int(py=triple[0].shape[0]) - 1
    var nnz = Int(py=triple[1].shape[0])
    var weights = knn_resolve_weights(_class_name(model), py_get(fields, "weights"))
    var codes = fields["_y_codes"]
    var values = fields["_class_values"]
    var outliers = fields["_outlier_values"]
    var columns = fields["_outlier_columns"]
    var classes_list = fields["_classes_list"]
    var n_out = len(classes_list)
    var n_classes = List[Int]()
    var outlier_cols = List[Int]()
    var total = 0
    for j in range(n_out):  # driver-loop: over the model's outputs (a few)
        n_classes.append(len(classes_list[j]))
        outlier_cols.append(Int(py=columns[j]))
        total += len(classes_list[j])
    var has_outlier = py_get(fields, "outlier_label_") is not None
    var labels = family_array(Python.tuple(max(nq, 1), n_out), "<i4", context)
    var proba = family_array(Python.tuple(max(nq * total, 1)), "<f4", context)
    var counts = family_array(Python.tuple(max(nq, 1)), "<i4", context)
    var request = RnVoteRequest(
        Int(py=classical_address(triple[0])), Int(py=classical_address(triple[1])),
        Int(py=classical_address(triple[2])), Int(py=classical_address(codes)), Int(py=classical_address(labels)),
        Int(py=classical_address(proba)), Int(py=classical_address(counts)), Int(py=classical_address(values)),
        Int(py=classical_address(outliers)), Int(py=family_field(fields, "n_samples_fit_")), nq, nnz, n_out,
        want_proba, weights == 1, skip, has_outlier, n_classes.copy(), outlier_cols.copy())
    var entry = neighbors_ops_entry(knn_ops_key(binding))
    with GILReleased(Python()):
        nb_radius_classify_call(entry, request)
    _ = triple
    _ = codes
    _ = values
    _ = outliers
    # PACK: scikit-learn's refusal and warning for queries with no neighbour
    if _empty_rows(counts, nq, context):
        if not has_outlier:
            raise Error("ValueError: No neighbors found for test samples " + _empty_list(counts, nq)
                        + ", you can try using larger radius, giving a label for outliers, or considering "
                        + "removing them from your dataset.")
        for j in range(n_out):  # driver-loop: over the model's outputs (a few)
            if outlier_cols[j] < 0:
                classical_warning("Outlier label " + family_repr(fields["outlier_label_"][j])
                                  + " is not in training classes. All class probabilities of outliers will be "
                                  + "assigned with 0.", b.UserWarning, context, metric_warning_location(2),
                                  "UserWarning")
    _ = counts
    var two_d = Bool(py=family_field(fields, "outputs_2d_"))
    if want_proba:
        var blocks = Python.list()
        var off = 0
        var src = Int(py=classical_address(proba))
        for j in range(n_out):  # driver-loop: over the model's outputs, one block copy each
            var block = family_array(Python.tuple(nq, n_classes[j]), "<f4", context)
            knn_copy_proba_block(Int(py=classical_address(block)), src, off, nq, n_classes[j])
            _ = py_call(blocks.append, block)
            off += nq * n_classes[j]
        _ = proba
        if two_d:
            return blocks
        var first = blocks[0]
        return first
    var wide = family_array(Python.tuple(nq, n_out) if two_d else Python.tuple(nq), "<i8", context)
    labels_cast(Int(py=classical_address(labels)), "<i4", Int(py=classical_address(wide)), "<i8", nq * n_out, context)
    _ = labels
    var names = py_get(fields, "_label_names")
    if names is not None and not two_d:
        var table = names
        if has_outlier and outlier_cols[0] < 0:
            # the str outlier label, not a class, decodes from the code one past the classes
            table = py_call(b.list, names)
            _ = py_call(table.append, fields["outlier_label_"][0])
        return classical_decode_labels(table, wide, labels_scope(model, context))
    return wide


def _rn_regress(model: PythonObject, kind: String, source: PythonObject, binding: PythonObject,
                tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """`predict(X)` of a RadiusNeighborsRegressor: one search, one average;
    a query with no neighbour is NaN with scikit-learn's warning."""
    var b = _b()
    var fields = py_fields(model)
    var y_cols = py_get(fields, "_y_cols")
    if y_cols is None:
        _ = classical_not_fitted_class(context)  # the active NotFittedError, as in _rn_classify
        raise Error("NotFittedError: mojolearn RadiusNeighborsRegressor: call fit before predict")
    var triple = _csr(model, kind, source, PythonObject(None), False, binding, tables, context)
    var nq = Int(py=triple[0].shape[0]) - 1
    var nnz = Int(py=triple[1].shape[0])
    var n_out = Int(py=y_cols.shape[0])
    var weights = knn_resolve_weights(_class_name(model), py_get(fields, "weights"))
    var two_d = Bool(py=family_field(fields, "outputs_2d_"))
    var out = family_array(Python.tuple(nq, n_out), "<f4", context)
    var counts = family_array(Python.tuple(max(nq, 1)), "<i4", context)
    var request = RnVoteRequest(
        Int(py=classical_address(triple[0])), Int(py=classical_address(triple[1])),
        Int(py=classical_address(triple[2])), Int(py=classical_address(y_cols)), Int(py=classical_address(out)),
        0, Int(py=classical_address(counts)), 0, 0, Int(py=family_field(fields, "n_samples_fit_")), nq, nnz, n_out,
        False, weights == 1, source is None, False, List[Int](), List[Int]())
    var entry = neighbors_ops_entry(knn_ops_key(binding))
    with GILReleased(Python()):
        nb_radius_regress_call(entry, request)
    _ = triple
    _ = y_cols
    if _empty_rows(counts, nq, context):
        classical_warning("One or more samples have no neighbors within specified radius; predicting NaN.",
                          b.UserWarning, context, metric_warning_location(2), "UserWarning")
    _ = counts
    if two_d:
        return out
    return labels_reshape(out, Python.tuple(nq), context)


def _rn_score(model: PythonObject, kind: String, args: PythonObject, classify: Bool, binding: PythonObject,
              tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """`score(X, y, sample_weight=None)`: accuracy (classifier) or R^2
    averaged uniformly over outputs (regressor), as the k-NN classes."""
    var mode = py_get(py_fields(model), "numeric_mode")
    if classify:
        var prediction = _rn_classify(model, kind, args[0], False, binding, tables, context)
        return PythonObject(classical_accuracy(args[1], prediction, args[2], mode, labels_scope(model, context)))
    var truth = admit_family(args[1], -1, "y", context).array
    var predicted = admit_family(_rn_regress(model, kind, args[0], binding, tables, context), -1, "prediction",
                                 context).array
    # the score binding's R^2 (lane untangle-bridges, 2026-12-02: was the metrics binding's)
    var score = estimator_binding(model, "_mojolearn_score", context)
    return mcls_score_r2(Python.tuple(score, truth, predicted, args[2],
                         PythonObject("uniform_average"), PythonObject(True), mode), context)


def radius_estimator_query(model: PythonObject, kind: String, op: String, args: PythonObject,
                           binding: PythonObject, tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """The `rn_*` queries of bindings/neighbor_query_native_door.mojo.
    rn_neighbors (X, radius, return_distance, sort_results); rn_graph (X,
    radius, mode, sort_results); rn_predict, rn_predict_proba (X, is_classifier);
    rn_score (X, y, sample_weight, is_classifier)."""
    classical_connect_numpy(context)
    if op == "rn_neighbors":
        return _rn_neighbors(model, kind, args, binding, tables, context)
    if op == "rn_graph":
        return _rn_graph(model, kind, args, binding, tables, context)
    if op == "rn_predict":
        if Bool(py=args[1]):
            return _rn_classify(model, kind, args[0], False, binding, tables, context)
        return _rn_regress(model, kind, args[0], binding, tables, context)
    if op == "rn_predict_proba":
        return _rn_classify(model, kind, args[0], True, binding, tables, context)
    if op == "rn_score":
        return _rn_score(model, kind, args, Bool(py=args[3]), binding, tables, context)
    raise Error("TypeError: unsupported native neighbor query for this model")
