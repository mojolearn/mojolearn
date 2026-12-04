# SPDX-License-Identifier: Apache-2.0
# PACK part and the operators of the GaussianMixture
# (python/mojolearn/mixture.py) and BayesianGaussianMixture
# (python/mojolearn/_expansion_cluster.py) door: fit, fit_predict, predict,
# predict_proba, score_samples, score, bic and aic, one native call per public
# method, reached from bindings/family_native_door.mojo for every
# `family_mix_*` operation.
#
# The door was bindings/mixture_public_native_pack.mojo (one file). UNPACK
# (bindings/mixture_public_native_unpack.mojo) reads the model and the
# arguments into typed values in the Python methods' refusal order; RUN
# (mixture/mixture_door_run.mojo, no Python import) holds the number
# refusals, the entry words and the bic / aic arithmetic; the numerical work
# is the typed provider call (`GmmDriver`, `BgmmDriver`: EM iterations and
# n_init restarts run inside one call per fit). This file allocates the
# public outputs, writes the fitted attributes with the names, shapes and
# dtypes the Python set, and dispatches the operations. Same entries, same
# inputs, same order: the bits do not move.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setattr, py_fields, py_setitem, py_item
from bindings.family_raw_attr_unpack import family_raw_has
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_array
from bindings.classical_validate_unpack import classical_check_x, classical_estimator_name
from bindings.classical_validate_run import classical_check_width
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.native_array_view_pack import native_array_ndarray_view
from bindings.svm_mixture_native_door import svm_mixture_operation
from providers.python.estimator_binding_pyapi_door import estimator_binding
from bindings.cluster_side_records_unpack import (
    cluster_is_subclass,
    cluster_record_put,
    cluster_record_drop,
)
from bindings.cluster_side_records_pack import cluster_record_get
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_entry
from core.mixture_native_api import (
    MIXTURE_NATIVE_CAPABILITIES, MIXTURE_CAP_FIT_PREDICT,
    MIXTURE_NATIVE_SCORE_SAMPLES, MIXTURE_NATIVE_PREDICT_PROBA, MIXTURE_NATIVE_PREDICT, MIXTURE_NATIVE_SCORE_BIC_AIC,
)
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside, estimator_feature_check, estimator_fit_begin, estimator_fit_end, estimator_fit_complete
from providers.python.estimator_tabular_boundary_pyapi_unpack import _target, _refusal
from bindings.py_optional import py_or_none
from bindings.operation_names_mix import (
    MIX_OPN_FAMILY_MIX_GMM_FIT, MIX_OPN_FAMILY_MIX_GMM_FIT_PREDICT, MIX_OPN_FAMILY_MIX_GMM_SCORE_SAMPLES,
    MIX_OPN_FAMILY_MIX_GMM_PREDICT_PROBA, MIX_OPN_FAMILY_MIX_GMM_PREDICT, MIX_OPN_FAMILY_MIX_GMM_BIC,
    MIX_OPN_FAMILY_MIX_GMM_AIC, MIX_OPN_FAMILY_MIX_BGMM_FIT, MIX_OPN_FAMILY_MIX_BGMM_FIT_PREDICT,
    MIX_OPN_FAMILY_MIX_BGMM_PREDICT, MIX_OPN_FAMILY_MIX_BGMM_PREDICT_PROBA, MIX_OPN_FAMILY_MIX_BGMM_SCORE_SAMPLES,
    MIX_OPN_FAMILY_MIX_BGMM_SCORE, MIX_OPN_FAMILY_MIX_GMM_PUBLIC_FIT,
    MIX_OPN_FAMILY_MIX_GMM_PUBLIC_SCORE,
    MIX_OPN_FAMILY_MIX_GMM_PUBLIC_INITIALIZE, MIX_OPN_FAMILY_MIX_GMM_PUBLIC_BINDING, MIX_OPN_FAMILY_MIX_GMM_PUBLIC_SAMPLE,
    MIX_OPN_FAMILY_MIX_GMM_PUBLIC_PREDICT,
)
from bindings.operation_names_svm import SVM_OPN_FAMILY_SVM_GMM_SAMPLE
from bindings.svm_keys_unpack import svm_keys
from providers.python.device_route_boundary_door import device_route_clear
from mixture.mixture_door_run import (
    gmm_fit_request, gmm_information,
    gmm_public_fitting, gmm_public_query, gmm_public_which, gmm_public_method, gmm_public_plain,
)
from bindings.mixture_public_native_unpack import (
    _GMM_ADMIT_SLOT, _GMM_OPERANDS_SLOT,
    _get, _get_or, _x_finite, _check_mode, _gmm_needs_ext, _gmm_connection, _gmm_score_call, _gmm_public_admit,
    gmm_default_refuse_options, gmm_fit_settings, gmm_fit_random_state,
)
from providers.python.member_xcluster_public_door import (
    bgmm_public_fit, bgmm_public_query, BGMM_PUBLIC_PREDICT, BGMM_PUBLIC_PREDICT_PROBA, BGMM_PUBLIC_SCORE_SAMPLES,
    BGMM_PUBLIC_SCORE, gmm_ext_public_fit, gmm_ext_public_query, gmm_ext_public_score, GMM_EXT_PREDICT,
)


# TOMBSTONE: _pack_f, _pack_i, _state, _by_type (the owned-Array copies of the BGMM entry's result blocks and the
# warm-state concatenation) deleted by lane typed-core-L4 wave 4h: both mixture classes publish views of the
# x_cluster member's blocks (providers/python/member_xcluster_public_door.mojo); recoverable at its parent commit.


# ----------------------------------------------------- GaussianMixture, default
def _gmm_default_fit(model: PythonObject, binding: PythonObject, source: PythonObject,
                     context: PythonObject, fit_predict: Bool) raises -> PythonObject:
    """The default fit (`gmm_fit`); returns (the float32 X it read, labels).

    `fit_predict` and a binding that exports `gmm_fit_predict` (the GPU
    binding; row N401): the fit writes predict(X) of the fitted model into
    `labels` (an int32 (n,) Array, the array `predict` returns) from its own
    device buffers, in the same crossing; X is not uploaded again. Else
    `labels` is None and the caller predicts as before."""
    py_setattr(model, "_ext", PythonObject(None))
    gmm_default_refuse_options(model)
    var x = admit_family(source, 2, "X", context).array
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var settings = gmm_fit_settings(model)
    var k = settings.k
    var weights = family_array(Python.tuple(k), "<f4", context)
    var means = family_array(Python.tuple(k, d), "<f4", context)
    var covariances = family_array(Python.tuple(k, d, d), "<f4", context)
    var precisions = family_array(Python.tuple(k, d, d), "<f4", context)
    var log_det = family_array(Python.tuple(k), "<f4", context)
    # n_iter, converged, lower_bound: a Mojo buffer (was a Python <f8 Array).
    var scalars = List[Float64](length=3, fill=0.0)
    _check_mode(binding, model, context)
    var connection = _gmm_connection(binding)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var labels = Optional[PythonObject]()
    if fit_predict and (connection.driver.metadata(MIXTURE_NATIVE_CAPABILITIES) & MIXTURE_CAP_FIT_PREDICT) != 0:
        labels = family_array(Python.tuple(n), "<i4", context)
    # The two names cross as NUL-terminated UTF-8 and are decoded by the
    # binding's own covariance_type_from_name / init_params_from_name.
    var covariance_name = settings.covariance_name
    var init_name = settings.init_name
    var random_state = gmm_fit_random_state(model)
    var request = gmm_fit_request(
        Int(py=classical_address(x)), Int(py=classical_address(weights)), Int(py=classical_address(means)),
        Int(py=classical_address(covariances)), Int(py=classical_address(precisions)),
        Int(py=classical_address(log_det)), Int(scalars.unsafe_ptr()),
        Int(py=classical_address(labels.value())) if Bool(labels) else 0,
        Int(covariance_name.as_c_string_slice().unsafe_ptr()), Int(init_name.as_c_string_slice().unsafe_ptr()),
        n, d, k, settings.max_iter, random_state, settings.tol, settings.reg_covar)
    var n_iter = 0
    try:
        with GILReleased(Python()):
            n_iter = connection.driver.fit(request)
    finally:
        # Every address above stays owned through the native call.
        _ = connection.provider
        _ = x
        _ = weights
        _ = means
        _ = covariances
        _ = precisions
        _ = log_det
        _ = scalars
        _ = labels
        _ = covariance_name
        _ = init_name
    py_setattr(model, "n_features_in_", PythonObject(d))
    py_setattr(model, "weights_", weights)
    py_setattr(model, "means_", means)
    py_setattr(model, "covariances_", covariances)
    py_setattr(model, "precisions_cholesky_", precisions)
    py_setattr(model, "log_det_chol_", log_det)
    py_setattr(model, "n_iter_", PythonObject(n_iter))
    py_setattr(model, "converged_", PythonObject(Int(scalars[1]) != 0))
    py_setattr(model, "lower_bound_", PythonObject(scalars[2]))
    _ = scalars^
    return Python.tuple(x, py_or_none(labels))


# ------------------------------------------- GaussianMixture, option parity
# TOMBSTONE: _gmm_ext_fit (the option-parity fit's ENTRY_BGMM call, its owned-Array copies of every entry block, the
# `_ext` score-words and warm-state copies) deleted by lane typed-core-L4 wave 4h:
# providers/python/member_xcluster_public_door.mojo `gmm_ext_public_fit` (the x_cluster member, kind 5 in plain mode,
# views of its blocks); recoverable at its parent commit.


def _gmm_bic_aic(model: PythonObject, binding: PythonObject, source: PythonObject,
                 context: PythonObject, admitted: Bool,
                 key: PythonObject) raises -> List[Float64]:
    """`GaussianMixture._score_bic_aic`: (score, bic, aic). `admitted`:
    `source` is the X the public door admitted (classical_check_x: 2-D,
    non-empty, finite, float32 in C order), used as is (lane perf2-cluster:
    X was admitted twice per query). `key`: the public query's record key."""
    if _get_or(model, "_ext", PythonObject(None)) is not None:
        # `_gmm_ext_bic_aic`: scikit-learn's `_n_parameters`, `bic` and
        # `aic`; the mean log-likelihood is the binding's float-float fold
        # over the rows divided by n.
        var x = source if admitted else _x_finite(source, "X", context)
        var n = Int(py=x.shape[0])
        var score = gmm_ext_public_score(model, estimator_binding(model, "_mojolearn_x_cluster", context), x,
                                         context)
        var means = _get(model, "means_")
        var k = Int(py=means.shape[0])
        var d = Int(py=means.shape[1])
        var nk = svm_keys()
        var ct = Int(py=py_item(context, nk[].k_family_mix_ctypes)[_get(model, "covariance_type")])
        _ = x^
        return gmm_information(score, n, k, d, ct)
    var x = source if admitted else admit_family(source, 2, "X", context).array
    # The entry's three float64 words land in a Mojo buffer (it was a Python
    # `<f8` array allocated per call and read back word by word).
    var result = List[Float64](length=3, fill=0.0)
    _gmm_score_call(model, binding, x, MIXTURE_NATIVE_SCORE_BIC_AIC, "score", Int(result.unsafe_ptr()), context,
                    key)
    _ = x^
    return result^


def _gmm_infer(model: PythonObject, binding: PythonObject, source: PythonObject, which: Int,
               context: PythonObject, admitted: Bool,
               key: PythonObject) raises -> PythonObject:
    """score_samples (0), predict_proba (1) or predict (2). `admitted` and
    `key` as in `_gmm_bic_aic`."""
    var ext = _get_or(model, "_ext", PythonObject(None))
    if ext is not None:
        var xe = source if admitted else _x_finite(source, "X", context)
        return gmm_ext_public_query(model, estimator_binding(model, "_mojolearn_x_cluster", context), xe, which,
                                    context)
    var x = source if admitted else admit_family(source, 2, "X", context).array
    return _gmm_default_infer(model, binding, x, which, context, key)


# TOMBSTONE: _gmm_ext_labels (the option-parity queries' owned-Array copies of the score entry's blocks) deleted by
# lane typed-core-L4 wave 4h: providers/python/member_xcluster_public_door.mojo `gmm_ext_public_query` (the member
# writes the one result into the returned array); recoverable at its parent commit.


def _gmm_default_infer(model: PythonObject, binding: PythonObject, x: PythonObject, which: Int,
                       context: PythonObject, key: PythonObject) raises -> PythonObject:
    var n = Int(py=x.shape[0])
    if which == 0:
        var out = family_array(Python.tuple(n), "<f4", context)
        _gmm_score_call(model, binding, x, MIXTURE_NATIVE_SCORE_SAMPLES, "score_samples", Int(py=classical_address(out)), context, key)
        _ = out  # the output stays owned through the native call above
        return out
    if which == 1:
        var k = 0
        var held = cluster_record_get(_GMM_OPERANDS_SLOT, model, key)
        if held is not None and held[0] is binding:
            k = Int(py=held[7])
        elif family_raw_has(model, "weights_"):
            k = Int(py=_get(model, "weights_").shape[0])
        var out = family_array(Python.tuple(n, k), "<f4", context)
        _gmm_score_call(model, binding, x, MIXTURE_NATIVE_PREDICT_PROBA, "predict_proba", Int(py=classical_address(out)), context, key)
        _ = out  # the output stays owned through the native call above
        return out
    var out = family_array(Python.tuple(n), "<i4", context)
    _gmm_score_call(model, binding, x, MIXTURE_NATIVE_PREDICT, "predict", Int(py=classical_address(out)), context, key)
    _ = out  # the output stays owned through the native call above
    return out


def _gmm_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GaussianMixture.fit`: args (binding, x_cluster binding, X); returns
    the float32 X it read."""
    if _gmm_needs_ext(model):
        return gmm_ext_public_fit(model, args[1], args[2], context)
    return _gmm_default_fit(model, args[0], args[2], context, False)[0]


# ------------------------------------------------- BayesianGaussianMixture
# TOMBSTONE: _bgmm_entry_fit (ENTRY_BGMM for one unpacked fit) deleted by lane typed-core-L4 wave 4h: the member's
# lent fit (`_mixture_lent_fit`); recoverable at its parent commit.


# TOMBSTONE: _bgmm_fit (BayesianGaussianMixture's ENTRY_BGMM fit and its owned-Array copies of every entry block,
# the warm-state `_state` and the `_score_words` copy) deleted by lane typed-core-L4 wave 4g:
# providers/python/member_xcluster_public_door.mojo `bgmm_public_fit` (the x_cluster member, kind 5, views of its
# blocks); recoverable at its parent commit.


# ------------------------------------------------------------------- door
def mixture_operation(model: PythonObject, operation: Int, args: PythonObject,
         context: PythonObject, admitted: Bool = False) raises -> PythonObject:
    """args[0] is the resolved binding; GaussianMixture fit and fit_predict
    also take the `_mojolearn_x_cluster` binding as args[1]; X is last.
    `admitted`: the public cluster door (providers/python/
    cluster_public_lifecycle_pyapi.mojo) admitted args[1] with
    classical_check_x; the BayesianGaussianMixture queries use it as is.
    `operation` is the leaf code of bindings/operation_names_mix.mojo
    (lane bw2-svm; the public block is last: one range test)."""
    classical_connect_numpy(context)
    if operation >= MIX_OPN_FAMILY_MIX_GMM_PUBLIC_FIT:
        return _gmm_public_operation(model, operation, args, context)
    if operation == MIX_OPN_FAMILY_MIX_GMM_FIT:
        _ = _gmm_fit(model, args, context)
        return model
    if operation == MIX_OPN_FAMILY_MIX_GMM_FIT_PREDICT:
        # `fit(X).predict(X)` on the float32 X the fit read; on the GPU
        # binding the fit returns those labels itself (N401).
        if not _gmm_needs_ext(model):
            var held = _gmm_default_fit(model, args[0], args[2], context, True)
            if held[1] is not None:
                return held[1]
            return _gmm_default_infer(model, args[0], held[0], 2, context, PythonObject(None))
        var x = _gmm_fit(model, args, context)
        if _get_or(model, "_ext", PythonObject(None)) is not None:
            return gmm_ext_public_query(model, estimator_binding(model, "_mojolearn_x_cluster", context), x,
                                        GMM_EXT_PREDICT, context)
        return _gmm_default_infer(model, args[0], x, 2, context, PythonObject(None))
    if operation == MIX_OPN_FAMILY_MIX_GMM_SCORE_SAMPLES:
        return _gmm_infer(model, args[0], args[1], 0, context, False, PythonObject(None))
    if operation == MIX_OPN_FAMILY_MIX_GMM_PREDICT_PROBA:
        return _gmm_infer(model, args[0], args[1], 1, context, False, PythonObject(None))
    if operation == MIX_OPN_FAMILY_MIX_GMM_PREDICT:
        return _gmm_infer(model, args[0], args[1], 2, context, False, PythonObject(None))
    if operation == MIX_OPN_FAMILY_MIX_GMM_BIC:
        return PythonObject(_gmm_bic_aic(model, args[0], args[1], context, False, PythonObject(None))[1])
    if operation == MIX_OPN_FAMILY_MIX_GMM_AIC:
        return PythonObject(_gmm_bic_aic(model, args[0], args[1], context, False, PythonObject(None))[2])
    # BayesianGaussianMixture (lane typed-core-L4 wave 4g): the x_cluster member adapter (kind 5, the view hold).
    if operation == MIX_OPN_FAMILY_MIX_BGMM_FIT:
        return bgmm_public_fit(model, args[0], args[1], False, context)
    if operation == MIX_OPN_FAMILY_MIX_BGMM_FIT_PREDICT:
        return bgmm_public_fit(model, args[0], args[1], True, context)
    if operation == MIX_OPN_FAMILY_MIX_BGMM_PREDICT:
        # the labels come from the device score (`bodies.argmax_row`: the
        # first largest log responsibility, the lowest index on a tie)
        return bgmm_public_query(model, args[0], args[1], BGMM_PUBLIC_PREDICT, context, admitted)
    if operation == MIX_OPN_FAMILY_MIX_BGMM_PREDICT_PROBA:
        # the exp of every log responsibility in the binding (bodies.exp_cell)
        return bgmm_public_query(model, args[0], args[1], BGMM_PUBLIC_PREDICT_PROBA, context, admitted)
    if operation == MIX_OPN_FAMILY_MIX_BGMM_SCORE_SAMPLES:
        return bgmm_public_query(model, args[0], args[1], BGMM_PUBLIC_SCORE_SAMPLES, context, admitted)
    if operation == MIX_OPN_FAMILY_MIX_BGMM_SCORE:
        # the float-float fold of log_prob_norm in the binding
        return bgmm_public_query(model, args[0], args[1], BGMM_PUBLIC_SCORE, context, admitted)
    raise Error("RuntimeError: unknown family operation " + String(operation))


# Public GaussianMixture lifecycle. The old Python _mode wrappers selected
# bindings, validated X/y, tracked fitted state and converted returned Arrays.
# This envelope preserves those responsibilities inside the native operation.
def _gmm_public_initialize(model: PythonObject, values: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = svm_keys()
    var names = py_item(context, nk[].k_gmm_public_parameters)
    var b = builtin_types()
    if py_type(names) is not b[].t_tuple or py_type(values) is not b[].t_tuple:
        raise Error("TypeError: GaussianMixture requires its connected constructor tuples")
    var fields = py_fields(model)
    # `device` is the constructor's last value. It is not one of the
    # parameters every operation admits again (`gmm_public_parameters`): an
    # instance without the field runs this installation's device. Its check
    # (unknown value, 'gpu' without a GPU set, 'cpu' for a class that has no
    # routed CPU form) is the shared constructor door's: the public
    # constructor of this class is the full-reset native constructor
    # (bindings/full_reset_constructor_native_door.mojo), which admits the
    # device before any field changes and drops the estimator's route.
    var count = len(names)
    if len(values) != count + 1:
        raise Error("TypeError: GaussianMixture constructor metadata differs")
    var device = values[count]
    var replacements = Python.list()
    for i in range(len(names)):  # driver-loop: fixed public constructor parameter schema
        if py_type(names[i]) is not b[].t_str:
            raise Error("TypeError: GaussianMixture parameter names require exact strings")
        var value = values[i]
        if String(names[i]) == "numeric_mode" and value is None:
            value = _get_or(model, "numeric_mode", PythonObject(None))
        if py_contains(fields, names[i]) and fields[names[i]] is not value:
            native_release_admit(fields[names[i]], context)
        _ = py_call(replacements.append, value)
    for i in range(len(names)):  # driver-loop: publish only after every replaced owner passed admission
        py_setitem(fields, names[i], replacements[i])
    py_setitem(fields, PythonObject("device"), device)
    device_route_clear(model)
    return PythonObject(None)


def _gmm_public_output(value: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = svm_keys()
    if py_get(context, nk[].k_ndarray) is None:
        return value
    if py_type(value) is py_item(context, nk[].k_array_class):
        return native_array_ndarray_view(value, context)
    if py_type(value) is py_type(Python.tuple()):
        var out = Python.list()
        for i in range(len(value)):  # driver-loop: returned sample arrays, not their numerical elements
            _ = py_call(out.append, _gmm_public_output(value[i], context))
        return py_call(builtin_types()[].t_tuple, out)
    return value


def _gmm_public_operation(model: PythonObject, operation: Int, args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    if py_type(args) is not py_type(Python.tuple()):
        raise Error("TypeError: GaussianMixture public arguments require a native tuple")
    # Passive subclasses of the connected owner are accepted: CPython's MRO
    # test (bindings/cluster_side_records.mojo), not a Python-level walk.
    var nk = svm_keys()
    if not cluster_is_subclass(py_type(model), py_item(context, nk[].k_gmm_public_class)):
        raise Error("TypeError: GaussianMixture requires its connected native class")
    if operation == MIX_OPN_FAMILY_MIX_GMM_PUBLIC_INITIALIZE:
        return _gmm_public_initialize(model, args, context)
    var fitting = gmm_public_fitting(operation)
    # The queries that read the fitted model and an admitted X.
    var query = gmm_public_query(operation)
    var admitted = _gmm_public_admit(model, context, fitting, query)
    var fields = admitted[0]
    var key = admitted[1]
    var recorded = Bool(py=admitted[2])
    if fitting:
        # A fit replaces the fitted state: release the old records now.
        cluster_record_drop(_GMM_ADMIT_SLOT, model)
        cluster_record_drop(_GMM_OPERANDS_SLOT, model)
    # The estimator's binding route (the shared estimator door, slot
    # `device_bindings_v1`): one record read and pointer compares on a hit.
    # Removed here: the per-call `estimator_binding(model, "_mojolearn_mixture", ...)`
    # and `estimator_binding(model, "_mojolearn_x_cluster", ...)` of this door
    # (mode String, offerings and connections reads, the process `_CPU_ONLY`
    # question, the live registry read) run once per estimator, at resolution.
    var binding = estimator_binding(model, "_mojolearn_mixture", context, False)
    if operation == MIX_OPN_FAMILY_MIX_GMM_PUBLIC_BINDING:
        _check_mode(binding, model, context)
        return binding
    # predict has one result for every caller (Andrew, 2026-11-22, lane
    # predict-dtype): the labels as a NumPy view, with no caller test. The
    # other public results keep the caller test.
    var outside = operation == MIX_OPN_FAMILY_MIX_GMM_PUBLIC_PREDICT or estimator_outside()
    if operation == MIX_OPN_FAMILY_MIX_GMM_PUBLIC_SAMPLE:
        host_inference_scalar(args[0], context)
        var result = svm_mixture_operation(model, SVM_OPN_FAMILY_SVM_GMM_SAMPLE, Python.tuple(binding, args[0]), context)
        return _gmm_public_output(result, context) if outside else result
    var guarded = fitting or query
    if guarded and not fitting:
        classical_require_fitted(model, False, gmm_public_method(operation), context)
    var source = args[0]
    var name = classical_estimator_name(model)
    var x = classical_check_x(source, name, context) if guarded else source
    var rows = Int(py=x.shape[0]) if guarded else -1
    var columns = Int(py=x.shape[1]) if guarded else -1
    if fitting:
        _target(args[1], rows, name, context)
    elif guarded:
        var fitted_width = py_get(fields, nk[].k_n_features_in_)
        if fitted_width is not None:
            classical_check_width(columns, Int(py=fitted_width), name)
        estimator_feature_check(model, fields, source, context)
    var prepared = PythonObject(None)
    if fitting:
        var cluster_binding = estimator_binding(model, "_mojolearn_x_cluster", context)
        # The admission probe names the entry the fit calls (the typed BGMM
        # transport; the door no longer calls x_cluster_call).
        _ = neural_descriptor_entry(cluster_binding, "bgmm_native_api_v1")
        prepared = Python.tuple(binding, cluster_binding, x)
    else:
        prepared = Python.tuple(binding, x)
    var depth = estimator_fit_begin(fields) if fitting else 0
    var result = PythonObject(None)
    try:
        if query:
            result = _gmm_public_query(model, operation, binding, x, context, key)
        else:
            result = mixture_operation(model, gmm_public_plain(operation), prepared, context)
    except problem:
        if guarded:
            var refused = _refusal(problem, fitting, depth > 0, rows, columns, name)
            raise refused^
        raise problem
    finally:
        if fitting:
            estimator_fit_end(model, depth)
    if fitting:
        estimator_fit_complete(model, source, False, context)
    if query and not recorded:
        # The full admission and the query passed for this key.
        cluster_record_put(_GMM_ADMIT_SLOT, model, key, PythonObject(True))
    return _gmm_public_output(result, context) if outside else result


def _gmm_public_query(model: PythonObject, operation: Int, binding: PythonObject, x: PythonObject,
                      context: PythonObject, key: PythonObject) raises -> PythonObject:
    """predict, predict_proba, score_samples and score on the X the public
    door admitted (classical_check_x: 2-D, non-empty, finite, float32 in C
    order): `mixture_operation`'s routes for those operations, without
    admitting X a second time (lane perf2-cluster)."""
    if operation == MIX_OPN_FAMILY_MIX_GMM_PUBLIC_SCORE:
        return PythonObject(_gmm_bic_aic(model, binding, x, context, True, key)[0])
    return _gmm_infer(model, binding, x, gmm_public_which(operation), context, True, key)
