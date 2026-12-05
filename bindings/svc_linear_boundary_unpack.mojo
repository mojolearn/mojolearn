# SPDX-License-Identifier: Apache-2.0
"""The parameter checks of LinearSVC / LinearSVR (python/mojolearn/svm.py):
`_LinearSVMBase._check_common`, multi_class, epsilon, and the [l1, l2]
strengths of the fit request, in the old public door's order. Read by the
LinearSvm member's UNPACK (providers/python/member_linear_svm_boundary_door.mojo
`linear_svm_member_words`), which is now the public door too (lane
typed-core-L2, wave 4); the old fit and query UNPACK is deleted (end of file).
"""
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family, admit_family_copied, admit_family_meta, admit_family_weights_array
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_type, py_contains, py_setitem, py_fields
from bindings.classical_arrays_door import classical_address
from bindings.family_common_unpack import (
    FAMILY_F32P,
    family_repr,
    family_str,
)
from bindings.family_common_pack import (
    family_call,
    family_array,
)
from core.admitted_weights import admitted_fill
from bindings.class_weight_boundary_unpack import CLASS_WEIGHT_SVC
from bindings.class_weight_rows_boundary_pack import class_weight_plan_admitted
from bindings.label_weights_boundary_unpack import label_weights_run
from core.label_weights_native_api import LabelWeightsRequest, LABEL_WEIGHTS_MULTIPLY, LABEL_WEIGHTS_ROWS
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from bindings.classical_labels_door import labels_type_name, classical_encode_labels
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.linear_svc_boundary_unpack import LinearSvcConnection, linear_svc_route
from core.linear_svc_native_api import LinearSvcOptions, LinearSvcFitRequest, LinearSvcWeightsState
from core.logistic_native_api import QnFitRequest, QnQueryRequest
from bindings.svc_common_unpack import (
    svc_builtins, svc_field, svc_attr, svc_has, svc_name, svc_float, svc_int, svc_truthy, svc_mode,
    svc_shape_of,
)
from bindings.svm_keys_unpack import svm_keys


# ---------------------------------------------------------------- parameters


def _linear_check_common(model: PythonObject, fields: PythonObject) raises:
    """`_LinearSVMBase._check_common`."""
    var b = svc_builtins()
    var operator = native_loaded_module("operator")
    var name = svc_name(model)
    var nk = svm_keys()
    var penalty = svc_field(fields, nk[].k_penalty, "penalty")
    var loss = svc_field(fields, nk[].k_loss, "loss")
    var c = svc_field(fields, nk[].k_C, "C")
    if not py_contains(Python.tuple(PythonObject("l1"), PythonObject("l2")), penalty):
        raise Error("Expected penalty to be one of ['l1', 'l2'], got " + family_repr(penalty))
    var losses = svc_attr(model, nk[].k__LOSSES)
    if not py_contains(losses, loss):
        raise Error("Expected loss to be one of " + family_repr(family_call(b.list, losses)) + ", got "
                    + family_repr(loss))
    if not Bool(py=family_call(operator.gt, c, PythonObject(0))):
        raise Error("mojolearn " + name + ": C must be positive, got " + family_str(c))
    if svc_truthy(svc_field(fields, nk[].k_penalized_intercept, "penalized_intercept")):
        raise Error("NotImplementedError: mojolearn " + name + ": penalized_intercept=True is not implemented "
                    + "(the reference appends a column of ones to X and fits without "
                    + "a bias, linear.cu:150-163); the intercept is never penalized here")
    # `_check_qn_solver_fields`
    var tol = svc_field(fields, nk[].k_tol, "tol")
    if not Bool(py=family_call(operator.gt, tol, PythonObject(0))):
        raise Error("mojolearn " + name + ": tol must be positive, got " + family_str(tol))
    var names: List[String] = ["max_iter", "linesearch_max_iter", "lbfgs_memory"]
    for i in range(3):  # small-loop(solver fields: three integer checks)
        var key = nk[].k_max_iter if i == 0 else (nk[].k_linesearch_max_iter if i == 1 else nk[].k_lbfgs_memory)
        var value = svc_field(fields, key, names[i])
        if (Bool(py=family_call(operator.ne, family_call(b.int, value), value))
                or Bool(py=family_call(operator.lt, value, PythonObject(1)))):
            raise Error("mojolearn " + name + ": " + names[i] + " must be a positive integer, got " + family_str(value))


def linear_svr_check_fields(model: PythonObject, fields: PythonObject) raises -> PythonObject:
    """LinearSVR.fit's parameter checks, in its order (epsilon, then
    `_check_common`); returns the epsilon field. Shared with the member
    admission (providers/python/member_linear_svm_boundary_door.mojo)."""
    var operator = native_loaded_module("operator")
    var nk = svm_keys()
    var epsilon = svc_field(fields, nk[].k_epsilon, "epsilon")
    if not (Bool(py=family_call(operator.le, PythonObject(0.0), epsilon))
            and Bool(py=family_call(operator.lt, epsilon, family_call(svc_builtins().float, PythonObject("inf"))))):
        raise Error("mojolearn LinearSVR: epsilon must be finite and non-negative, got " + family_str(epsilon))
    _linear_check_common(model, fields)
    return epsilon


def linear_svc_check_fields(model: PythonObject, fields: PythonObject) raises:
    """LinearSVC.fit's parameter checks, in its order (multi_class, then
    `_check_common`). Shared with the member admission."""
    var operator = native_loaded_module("operator")
    var nk = svm_keys()
    var multi_class = svc_field(fields, nk[].k_multi_class, "multi_class")
    if Bool(py=family_call(operator.ne, multi_class, PythonObject("ovr"))):
        raise Error("mojolearn LinearSVC: multi_class must be 'ovr', got " + family_repr(multi_class))
    _linear_check_common(model, fields)


def linear_svm_strengths(fields: PythonObject) raises -> Array[Float64, 2]:
    """[l1, l2] strengths of the fit request (1/C on the chosen penalty)."""
    return _linear_strengths_values(fields)


def _linear_strengths_values(fields: PythonObject) raises -> Array[Float64, 2]:
    var nk = svm_keys()
    var inv_c = 1.0 / svc_float(svc_field(fields, nk[].k_C, "C"))
    if String(svc_field(fields, nk[].k_penalty, "penalty")) == "l1":
        var values: Array[Float64, 2] = [inv_c, 0.0]
        return values^
    var values: Array[Float64, 2] = [0.0, inv_c]
    return values^


# ---------------------------------------------------------------- deleted
# The fit and query UNPACK of the old public door (`_qn_row_weights`, `LinearSvrFitUnpacked` / `linear_svr_fit_unpack`,
# `LinearSvcFitUnpacked` / `linear_svc_fit_unpack`, `LinearSvcCodesUnpacked` /
# `linear_svc_codes_unpack`) is deleted (lane typed-core-L2, wave 4; recoverable
# at f2ed0dbf1e): the public operations are the LinearSvm member's
# (providers/python/member_linear_svm_boundary_door.mojo THE PUBLIC DOOR), whose
# class weights are core/member_class_weight.mojo's (the same plan and product).
# `_class_weight_message` moved whole to bindings/member_class_weight_unpack.mojo,
# its one caller (lane typed-core-L2, wave 5).
