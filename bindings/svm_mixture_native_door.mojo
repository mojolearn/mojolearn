# SPDX-License-Identifier: Apache-2.0
# LinearSVC `decision_function`, LinearSVR `predict` and GaussianMixture
# `sample`, one native call each (python/mojolearn/svm.py, mixture.py). The
# shell hands over the binding `_bind` resolved; this owner makes the Python
# methods' refusals, allocates the outputs and runs the binding's
# `qn_decision_function` / `gmm_sample` with the argument lists their
# bindings document. Same entries, same inputs: the bits do not move.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_raw_attr_unpack import family_raw_has
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_entry
from bindings.py_balanced import py_call, py_type, py_get, py_fields
from bindings.mode_answer_door import fast_answers_compiled_code
from core.mode_answer import MODE_FAMILY_MIXTURE
from bindings.classical_arrays_door import classical_address
from bindings.linear_svc_boundary_unpack import LinearSvcConnection, linear_svc_route, linear_svc_run_query
from core.linear_svc_native_api import LinearSvcScores
from core.logistic_native_api import QnQueryRequest, QN_NATIVE_DECISION
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import (
    family_repr,
    family_is_int,
    family_isinstance,
)
from bindings.family_common_pack import (
    family_call,
    family_entry,
    family_array,
)
from providers.python.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from providers.python.family_public_lifecycle_run import FamilyLifecycle
from bindings.operation_names_svm import (
    SVM_OPN_FAMILY_SVM_LINEAR_SVC_DECISION, SVM_OPN_FAMILY_SVM_LINEAR_SVR_PREDICT, SVM_OPN_FAMILY_SVM_GMM_SAMPLE,
)
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal
from bindings.svm_keys_unpack import svm_keys
from bindings.py_balanced import py_item


@fieldwise_init
struct QnScoreInput(Movable):
    var source: PythonObject
    var rows: Int
    var features: Int
    var intercept: Bool


def _qn_score_input(model: PythonObject, source: PythonObject, context: PythonObject) raises -> QnScoreInput:
    var bt = builtin_types()
    var x = admit_family(source, 2, "X", context).array
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    if d != Int(py=family_raw_get(model, "n_features_in_")):
        raise Error("mojolearn " + String(py_type(model).__name__) + " feature count differs from fit")
    var intercept = Bool(py=py_call(bt[].t_bool, family_raw_get(model, "fit_intercept")))
    return QnScoreInput(x, n, d, intercept)


def _qn_scores(model: PythonObject, source: PythonObject, n_targets: Int,
               context: PythonObject) raises -> PythonObject:
    """LinearSVC decision / LinearSVR predict scores; the driver is the
    estimator's held route (`linear_svc_route`), not a per-call binding."""
    var inputs = _qn_score_input(model, source, context)
    var result = family_array(Python.tuple(inputs.rows, n_targets), "<f4", context) if n_targets > 1 else family_array(Python.tuple(inputs.rows), "<f4", context)
    var w = family_raw_get(model, "_w")
    var connection = linear_svc_route(model, py_fields(model), context)
    var request = QnQueryRequest(Int(py=classical_address(inputs.source)), Int(py=classical_address(w)),
        Int(py=classical_address(result)), 0, inputs.rows, inputs.features,
        n_targets if n_targets > 1 else 1, inputs.intercept, False)
    linear_svc_run_query(connection, QN_NATIVE_DECISION, request)
    _ = inputs
    _ = w
    return result


def _qn_scores_native(model: PythonObject, connection: LinearSvcConnection, source: PythonObject,
    n_targets: Int, context: PythonObject) raises -> LinearSvcScores:
    var inputs = _qn_score_input(model, source, context)
    var result = LinearSvcScores(inputs.rows, n_targets)
    var w = family_raw_get(model, "_w")
    var request = QnQueryRequest(Int(py=classical_address(inputs.source)), Int(py=classical_address(w)),
        Int(result.values.unsafe_ptr()), 0, inputs.rows, inputs.features,
        n_targets if n_targets > 1 else 1, inputs.intercept, False)
    linear_svc_run_query(connection, QN_NATIVE_DECISION, request)
    _ = inputs
    _ = w
    _ = result
    return result^


def _class_count(classes: PythonObject) raises -> Int:
    """`len(classes_)` of a list, a tuple or an array, read natively."""
    var b = native_loaded_module("builtins")
    if py_type(classes) is b.list or py_type(classes) is b.tuple:
        return len(classes)
    # an array has a shape; a list subclass (`_labels.ClassLabels`) does not
    if Bool(py=py_call(b.hasattr, classes, PythonObject("shape"))):
        return Int(py=classes.shape[0])
    return len(classes)


def _gmm_sample(model: PythonObject, binding: PythonObject, n_samples: PythonObject,
                context: PythonObject) raises -> PythonObject:
    """`GaussianMixture.sample(n_samples)`: (X, y)."""
    var bt = builtin_types()
    var operator = native_loaded_module("operator")
    if family_raw_get_or(model, "_ext", PythonObject(None)) is not None:
        raise Error("NotImplementedError: mojolearn GaussianMixture: sample() is the default fit's; a fit with "
                    + "the options routed to x_cluster does not sample (x_cluster/NOT_IMPLEMENTED.tsv)")
    if not family_raw_has(model, "weights_"):
        raise Error("mojolearn GaussianMixture: call fit before sample")
    if not family_is_int(n_samples):
        raise Error("TypeError: mojolearn GaussianMixture: n_samples must be an int")
    var seed = family_raw_get(model, "random_state")
    var seed_ok = family_is_int(seed)
    if seed_ok:
        seed_ok = Bool(py=family_call(operator.le, PythonObject(0), seed)) and Bool(
            py=family_call(operator.lt, seed, family_call(operator.lshift, PythonObject(1), PythonObject(64))))
    if not seed_ok:
        raise Error("mojolearn GaussianMixture: sample needs random_state to be an int in "
                    + "[0, 2**64), got " + family_repr(seed) + "; it is the key of every draw (DEVIATION 2791)")
    var n = Int(py=family_call(bt[].t_int, n_samples))
    var weights = family_raw_get(model, "weights_")
    var k = Int(py=weights.shape[0])
    var d = Int(py=family_raw_get(model, "n_features_in_"))
    var means = family_raw_get(model, "means_")
    var covariances = family_raw_get(model, "covariances_")
    var precisions = family_raw_get(model, "precisions_cholesky_")
    var log_det = family_raw_get(model, "log_det_chol_")
    # Never a zero-length buffer: a refused n still addresses real memory.
    var rows = max(n, 1)
    var x = family_array(Python.tuple(rows, d), "<f4", context)
    var y = family_array(Python.tuple(rows), "<i4", context)
    # `_extension`: the binary's own compile-time mode must be the one requested.
    var fields = py_fields(model)
    var nk = svm_keys()
    var want = py_get(fields, nk[].k_numeric_mode, PythonObject(None))
    if want is None or not Bool(py=py_call(bt[].t_bool, want)):
        want = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    var getter = neural_descriptor_entry(binding, "mixture_numeric_mode", False)
    if getter is not None:
        var got = Int(py=family_call(bt[].t_int, family_call(getter)))
        var wanted = py_get(py_item(context, nk[].k_family_gmm_mode_codes), want, PythonObject(None))
        if (wanted is None or Int(py=wanted) != got) and not fast_answers_compiled_code(
                want, py_item(context, nk[].k_family_gmm_mode_codes), got, MODE_FAMILY_MIXTURE):
            raise Error("RuntimeError: mojolearn GaussianMixture: numeric_mode=" + family_repr(want) + " was requested "
                        + "but " + String(py_item(py_fields(binding), nk[].k___name__)) + " reports compile-time mode code "
                        + String(got) + "; rebuild it with bash bindings/build_mixture.sh")
    var converged = 1 if Bool(py=py_call(bt[].t_bool, family_raw_get(model, "converged_"))) else 0
    # ORDER MATCHES bindings/_mojolearn_mixture.mojo::gmm_sample_binding:
    # weights, means, covariances, precisions_chol, log_det_chol, X out, y out;
    # k, d, n_iter, converged, lower_bound, n (0: no X is read);
    # n_samples, random_state low 32 bits, random_state high 32 bits.
    _ = family_call(neural_descriptor_entry(binding, "gmm_sample"),
                    Python.list(classical_address(weights), classical_address(means), classical_address(covariances),
                                classical_address(precisions), classical_address(log_det), classical_address(x),
                                classical_address(y)),
                    Python.list(PythonObject(k), PythonObject(d), family_raw_get(model, "n_iter_"),
                                PythonObject(converged), family_raw_get(model, "lower_bound_"),
                                PythonObject(0)),
                    Python.list(PythonObject(n), family_call(operator.and_, seed, PythonObject(0xFFFFFFFF)),
                                family_call(operator.rshift, seed, PythonObject(32))))
    _ = covariances  # keep the Python object alive through the native call above
    _ = means  # keep the Python object alive through the native call above
    _ = weights  # keep the Python object alive through the native call above
    _ = x  # keep the Python object alive through the native call above
    _ = log_det  # keep the Python object alive through the native call above
    _ = precisions  # keep the Python object alive through the native call above
    _ = y  # keep the Python object alive through the native call above
    _ = weights^
    _ = means^
    _ = covariances^
    _ = precisions^
    _ = log_det^
    return Python.tuple(x, y)


def _svm_mixture_operation_route(model: PythonObject, operation: Int, args: PythonObject,
                                 context: PythonObject) raises -> PythonObject:
    """args[0] is the resolved binding for GaussianMixture.sample; the
    linear machines take their driver from the estimator's route (args[0]
    is None for them)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVC_DECISION:
        if not Bool(py=family_call(b.hasattr, model, PythonObject("_w"))):
            raise Error("mojolearn LinearSVC: call fit first")
        var n_classes = _class_count(py_call(b.getattr, model, PythonObject("classes_")))
        return _qn_scores(model, args[1], 1 if n_classes == 2 else n_classes, context)
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVR_PREDICT:
        if not Bool(py=family_call(b.hasattr, model, PythonObject("_w"))):
            raise Error("mojolearn LinearSVR: call fit before predict")
        return _qn_scores(model, args[1], 1, context)
    if operation == SVM_OPN_FAMILY_SVM_GMM_SAMPLE:
        return _gmm_sample(model, args[0], args[1], context)
    raise Error("RuntimeError: unknown svm/mixture operation " + String(operation))


def svm_mixture_unknown_operation(operation: String) raises:
    """A `family_svm_*` name the operation table does not hold (the shells
    pass table names only): the text the name chain raised."""
    raise Error("RuntimeError: unknown svm/mixture operation " + operation)


def _svm_lifecycle(operation: Int) -> FamilyLifecycle:
    """The lifecycle of LinearSVC's decision and LinearSVR's predict (lane
    bw2-svm: moved from the shared name chain of
    providers/python/family_public_lifecycle_run.mojo, same flags)."""
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVC_DECISION:
        return FamilyLifecycle("decision_function", scan=True, replace=False)
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVR_PREDICT:
        return FamilyLifecycle("predict", scan=True, replace=False)
    return FamilyLifecycle("")


def svm_mixture_operation(model: PythonObject, operation: Int, args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """The public operation: the estimators that formerly took the `_mode`
    class-creation wrappers run their whole lifecycle around the owner
    (providers/python/family_public_lifecycle_pyapi.mojo); every other
    operation goes straight to the owner. `operation` is the leaf code of
    bindings/operation_names_svm.mojo."""
    var lifecycle = _svm_lifecycle(operation)
    if lifecycle.method.byte_length() == 0:
        return _svm_mixture_operation_route(model, operation, args, context)
    # The lifecycle's operation parameter is not read (its text is the spec's method).
    var call = family_lifecycle_begin(model, "", lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _svm_mixture_operation_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)
