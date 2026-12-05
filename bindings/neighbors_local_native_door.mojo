# SPDX-License-Identifier: Apache-2.0
# One native call per public method (lane native-neighbors-20261024): NearestCentroid public methods (LocalOutlierFactor and KNNImputer: providers/python/xneighbors_public_door.mojo)
# (python/mojolearn/_expansion_neighbors.py).
# Each `family_xn_loc_*` operation validates, prepares, runs the family's compiled
# kernels and returns, with the former Python method's refusals, operations
# and arithmetic order.
#
# The shell hands over the binding `_bind()` resolved (the x_neighbors
# binding of the estimator's numeric mode) first in `args`. LOF and NC use
# native plans and fixed request envelopes; KNNImputer's typed RUN is
# neighbors/knn_imputer_run.mojo. The A/B arms the module
# read at import (MOJOLEARN_XN_UNFUSED_KNN, MOJOLEARN_XN_UNCOMPACT_IMPUTE)
# are the import-time values in the context
# (`family_xn_loc_flags`). MOJOLEARN_NC_SPLIT_OPS (the split NearestCentroid fit) was deleted 2026-11-24
# (lane ab-outcome-3, LOSER; docs/TOMBSTONES.md). The opt-in lazy output map (MOJOLEARN_XN_LAZY_OUT) is a
# memory arm only: outputs are zero-filled Arrays either way, same values.
# Scalars derived on the host (the contamination percentile, the prior
# checks) are the same binary64 operations in the same order; products that
# feed a sum are pinned (`pinned_mul_f64`), since Python never fuses.
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_prepared_owner_unpack import (
    prepared_get, prepared_put, prepared_drop, prepared_key_add, prepared_key_same,
)
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from bindings.classical_pandas_door import classical_admit_value
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.label_admission_native_unpack import labels_primitive_kind
from bindings.host_sparse_native_door import host_sparse_format
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.family_common_unpack import family_repr, family_isinstance
from bindings.family_common_pack import family_call, family_field
from bindings.classical_labels_door import labels_decode_i32_codes
from neighbors.neighbors_local_run import (
    local_check_n_neighbors, lof_refuse_metric, lof_refuse_metric_params, lof_check_contamination,
    imp_refuse_missing_values, imp_refuse_metric, imp_refuse_weights, imp_round_f32,
)
from bindings.admitted_input_unpack import admitted_array



# ------------------------------------------------------------------ glue


comptime _LOCAL_STATE_SLOT = "neighbors_local_state_v1"


def _admit_local_state(model: PythonObject, context: PythonObject, fitting: Bool = False) raises -> PythonObject:
    # Mutable settings are re-admitted before comparison, coercion or truth
    # slots. Input metadata is captured by the consuming native buffer helper.
    # The admitted state's identity stamp (every slot object and, for exact
    # list/tuple/dict containers, their items) lives in the native prepared
    # registry, outside `__dict__`, weakly keyed by the model: while it is
    # unchanged a query skips the re-admission, as knn's resident stamp does.
    # `classes_` is re-admitted on every call (an object-dtype label array can
    # change in place without an identity change), like knn's class lists.
    # Perf (perf2-neighbors): returns that admitted label list (None when the
    # model has no `classes_` or at fit), so NearestCentroid predict/score
    # reuse it instead of building it a second time per call.
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546); PACK returns None when absent.
    var labels = Optional[PythonObject]()
    classical_check_layout(model, context)
    var fields = py_fields(model)
    var scalars = Python.tuple("metric", "p", "contamination", "n_neighbors", "novelty", "shrink_threshold",
        "missing_values", "weights", "add_indicator", "keep_empty_features", "n_features_in_",
        "n_neighbors_", "n_samples_fit_", "offset_")
    var values = Python.tuple("metric_params", "priors", "classes_", "_fit_X", "_fit_dist", "_lrd",
        "centroids_", "class_prior_", "within_class_std_dev_", "_valid", "_miss_cols",
        "negative_outlier_factor_")
    var mods = NativeModules()
    var stamp = Python.list()
    for i in range(len(scalars)):  # small-loop(fixed scalar parameter and fitted-state schema)
        prepared_key_add(mods, stamp, py_get(fields, scalars[i]))
    for i in range(len(values)):  # small-loop(fixed native container and buffer owners)
        if String(values[i]) != "classes_":
            prepared_key_add(mods, stamp, py_get(fields, values[i]))
    var record = prepared_get(mods, _LOCAL_STATE_SLOT, model)
    if record is not None and prepared_key_same(record, stamp):
        var classes = py_get(fields, "classes_")
        if classes is not None:
            var listed = classifier_label_list(classes, context)
            classical_admit_value(listed, context)
            labels = listed
    else:
        for i in range(len(scalars)):  # small-loop(fixed scalar parameter and fitted-state schema)
            var value = py_get(fields, scalars[i])
            if value is not None:
                host_inference_scalar(value, context, True)
        for i in range(len(values)):  # small-loop(fixed native container and buffer owners)
            var value = py_get(fields, values[i])
            if value is not None:
                if String(values[i]) == "classes_":
                    var listed = classifier_label_list(value, context)
                    classical_admit_value(listed, context)
                    labels = listed
                else:
                    classical_admit_value(value, context)
    if fitting:
        # Fit replaces the fitted slots: never retain the old arrays.
        prepared_drop(mods, _LOCAL_STATE_SLOT, model)
        return PythonObject(None)
    if record is None or not prepared_key_same(record, stamp):
        for i in range(len(stamp)):  # driver-loop: over the stamp objects, refusing a self-reference
            if stamp[i] is model:
                if labels:
                    return labels.value()
                return PythonObject(None)
        prepared_put(mods, _LOCAL_STATE_SLOT, model, stamp)
    if labels:
        return labels.value()
    return PythonObject(None)


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _truth(value: PythonObject) raises -> Bool:
    """`bool(value)`, as an `if` or `and`/`or` took it."""
    # Perf (perf2-neighbors): an exact bool or None has no truth protocol to
    # run; read it by identity instead of a Python `bool()` call.
    if value is None:
        return False
    if py_type(value) is _b().bool:
        return value is PythonObject(True)
    return Bool(py=family_call(_b().bool, value))


def _int_word(value: PythonObject) raises -> Int:
    """`int(value)`; an exact int is read without the Python call
    (perf2-neighbors)."""
    if py_type(value) is _b().int:
        return Int(py=value)
    return Int(py=family_call(_b().int, value))


def _eq(a: PythonObject, b: PythonObject) raises -> Bool:
    """`bool(a == b)`."""
    # Perf (perf2-neighbors): two exact strs compare natively (str equality
    # runs no user protocol); anything else keeps `operator.eq`.
    var bi = _b()
    if py_type(a) is bi.str and py_type(b) is bi.str:
        return String(py=a) == String(py=b)
    return _truth(family_call(native_loaded_module("operator").eq, a, b))


def _ne(a: PythonObject, b: PythonObject) raises -> Bool:
    """`bool(a != b)`."""
    var bi = _b()
    if py_type(a) is bi.str and py_type(b) is bi.str:
        return String(py=a) != String(py=b)
    return _truth(family_call(native_loaded_module("operator").ne, a, b))


def _flag(context: PythonObject, name: String) raises -> Bool:
    """An A/B arm the module read at import."""
    return Bool(py=context["family_xn_loc_flags"][PythonObject(name)])


def _rows(a: PythonObject) raises -> Int:
    return Int(py=a.shape[0])


def _cols(a: PythonObject) raises -> Int:
    return Int(py=a.shape[1])


def _size(a: PythonObject) raises -> Int:
    return Int(py=a.size)


def _f32(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_f32(X)`: `as_f32_c(_dense(X), ndim=2, name="X")`."""
    return admit_family(source, 2, "X", context, dense=True).array


def _out(shape: PythonObject, typestr: String, context: PythonObject) raises -> PythonObject:
    """`empty(shape, typestr)` / `_empty_out(shape)`: a new zero-filled Array."""
    return admitted_array(shape, typestr, context)


def _i(v: Int) -> PythonObject:
    return PythonObject(v)


def _f32_scalar(value: PythonObject) raises -> Float64:
    """`_f32_scalar(v)`: `float(v)` rounded once to float32."""
    return imp_round_f32(Float64(py=family_call(_b().float, value)))


# ------------------------------------------------------------------ LOF


def _lof_error_scalar(value: PythonObject, context: PythonObject) raises -> String:
    # These owners have passed scalar admission. Array repr enters NumPy's
    # Python printing/formatter hooks even for an exact native zero-D buffer.
    if py_type(value) is py_get(context, "ndarray"):
        return "<native scalar array>"
    return family_repr(value)


def _lof_check(fields: PythonObject, context: PythonObject) raises:
    """`LocalOutlierFactor._check_params`."""
    var b = _b()
    var metric = family_field(fields, "metric")
    var p = family_field(fields, "p")
    if not (_eq(metric, PythonObject("euclidean")) or (_eq(metric, PythonObject("minkowski")) and _eq(p, PythonObject(2)))):
        lof_refuse_metric(_lof_error_scalar(metric, context), _lof_error_scalar(p, context))
    if _truth(family_field(fields, "metric_params")):
        lof_refuse_metric_params()
    var contamination = family_field(fields, "contamination")
    if _ne(contamination, PythonObject("auto")):
        lof_check_contamination(Float64(py=family_call(b.float, contamination)))
    local_check_n_neighbors(Int(py=family_call(b.int, family_field(fields, "n_neighbors"))))


# LocalOutlierFactor's fit, fit_predict, score_samples, decision_function and
# predict are adapters over the XNEIGHBORS member, kind 1
# (providers/python/xneighbors_public_door.mojo `xn_local_public_operation`,
# wave 4i, lane typed-core-L4). Deleted here: _LofFitOperands,
# _lof_fit_unpack, _lof_fit_pack, _lof_fit, _lof_fit_predict, _lof_novelty,
# _LofQueryOperands, _lof_query_unpack, _lof_query, _lof_score_samples,
# _lof_decision, _lof_predict (same kernels: neighbors/lof_run.mojo, run by
# core/xneighbors_member.mojo `_lof_fit` / `_lof_query`); recoverable at the
# parent of the commit that removed them.


# ------------------------------------------------------------ NearestCentroid


def _class_array(classes: PythonObject, codes: List[Int32], context: PythonObject) raises -> PythonObject:
    """`_class_array(classes, codes)`: int or bool classes an int64 Array,
    real classes a float64 Array, other labels a list (`decode_labels`)."""
    # Perf (perf2-neighbors): an exact int/bool/float label answers the kind
    # tests by its type, and `int()`/`float()` of an exact int/float is the
    # object itself, so only other labels pay the Python calls.
    var b = _b()
    var k = len(classes)
    var all_int = True
    for i in range(k):  # driver-loop: over the k class labels (kind test)
        var cls = py_type(classes[i])
        if cls is not b.int and cls is not b.bool and not family_isinstance(classes[i], Python.tuple(b.bool, b.int)):
            all_int = False
            break
    if all_int:
        var ints = Python.list()
        for i in range(k):  # driver-loop: over the k class values
            var label = classes[i]
            _ = py_call(ints.append, label if py_type(label) is b.int else family_call(b.int, label))
        return labels_decode_i32_codes(ints, codes, context)
    var all_real = True
    for i in range(k):  # driver-loop: over the k class labels (kind test)
        var cls = py_type(classes[i])
        if cls is not b.int and cls is not b.float and not family_isinstance(classes[i], Python.tuple(b.int, b.float)):
            all_real = False
            break
    if all_real:
        var reals = Python.list()
        for i in range(k):  # driver-loop: over the k class labels as floats
            var label = classes[i]
            _ = py_call(reals.append, label if py_type(label) is b.float else family_call(b.float, label))
        return labels_decode_i32_codes(reals, codes, context)
    return labels_decode_i32_codes(classes, codes, context)


# TOMBSTONE: NearestCentroid's own door (`_NcFitOperands`, `_nc_fit_unpack`, `_nc_fit`, `_NcQueryOperands`,
# `_nc_query_unpack`, `_nc_predict_values`, `_nc_predict`, `_nc_scored_unpack`, `_nc_decision`,
# `_nc_probabilities`, `_nc_predict_proba`, `_nc_predict_log_proba`, `_nc_score`) deleted by lane typed-core-L4
# wave 5: the class is an adapter over the XNEIGHBORS member, kind 0 (providers/python/xneighbors_public_door.mojo
# section "NearestCentroid": the same neighbors/nearest_centroid_run.mojo kernels, same requests). `_class_array`
# stays (the adapter's label decode). Recoverable at d8227f9461.


# ------------------------------------------------------------- KNNImputer
#
# Door split (lane dw-neighbors-b, 2026-11-21): UNPACK reads the fields and
# admits X into a typed request, RUN is neighbors/knn_imputer_run.mojo (no
# Python object; one GIL release around it), PACK publishes. Only the fitted
# rows and the public result are Arrays; every intermediate is RUN's scratch.


def _imp_check(fields: PythonObject, context: PythonObject) raises:
    """`KNNImputer._check`."""
    var b = _b()
    var mv = family_field(fields, "missing_values")
    # The former numbers.Real test, by exact class identity: isinstance with
    # the numbers ABC runs ABCMeta.__instancecheck__ (a Python frame) on every
    # fit. Kinds 3 and 4 are the exact native integer and real scalar classes
    # (Python and connected NumPy); bool and NumPy bool_ (kind 2) are refused
    # as before.
    if (mv is None or family_isinstance(mv, Python.tuple(b.str, b.bool))
            or labels_primitive_kind(py_type(mv), context) < 3):
        imp_refuse_missing_values()
    if _ne(family_field(fields, "metric"), PythonObject("nan_euclidean")):
        imp_refuse_metric()
    if not py_contains(Python.tuple(PythonObject("uniform"), PythonObject("distance")), family_field(fields, "weights")):
        imp_refuse_weights()


def _imp_missing(fields: PythonObject, count: Int) raises -> Tuple[Bool, Float64]:
    """`KNNImputer._masked`'s decision as (mask, missing): a number's cells
    become NaN (the number rounded once to float32); NaN and an empty X mask
    nothing."""
    var mv = family_field(fields, "missing_values")
    if _eq(mv, mv) and count != 0:
        return (True, _f32_scalar(mv))
    return (False, Float64(0.0))


# KNNImputer's fit, transform and fit_transform are adapters over the
# XNEIGHBORS member, kind 9 (providers/python/xneighbors_public_door.mojo,
# section "KNNImputer", wave 4i, lane typed-core-L4). Deleted here: _imp_fit,
# _imp_transform (same requests, run by core/xneighbors_member.mojo `_im_fit` /
# `_im_transform`); recoverable at the parent of the commit that removed them.




# ------------------------------------------------------------------ door


def neighbors_local_admit(model: PythonObject, operation: String, mut args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """The door's admissions ahead of every operation, in its order: NumPy,
    the fitted and parameter state (`_admit_local_state`), each dense data
    argument, then the binding (`xn_admit_arguments`, which replaces `args`).
    Returns NearestCentroid's admitted label list (None otherwise). Shared with
    the LocalOutlierFactor adapters (providers/python/xneighbors_public_door.mojo)."""
    classical_connect_numpy(context)
    var labels = _admit_local_state(model, context, operation.endswith("_fit") or "_fit_" in operation)
    for i in range(1, len(args)):  # small-loop(public data arguments, before native preparation)
        if host_sparse_format(args[i]).byte_length() == 0:
            classical_admit_value(args[i], context)
    args = xn_admit_arguments(args, context)
    return labels


# TOMBSTONE: `_neighbors_local_operation`, `neighbors_local_operation` (the local family's dispatch) deleted by
# lane typed-core-L4 wave 5: every `family_xn_loc_*` operation (LocalOutlierFactor, KNNImputer, NearestCentroid)
# is routed to providers/python/xneighbors_public_door.mojo `xn_local_public_operation` (the same lifecycle).
# Recoverable at d8227f9461.
