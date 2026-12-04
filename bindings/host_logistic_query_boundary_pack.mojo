# SPDX-License-Identifier: Apache-2.0
"""One host Logistic admission shared by public inference and score."""
# The PACK half of the former `bindings/host_logistic_query_boundary.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/host_logistic_query_boundary_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_contains
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.host_logistic_native_door import host_logistic_classes, host_logistic_inference
from bindings.host_rest_keys_unpack import host_rest_keys
from bindings.py_balanced import py_item
from bindings.host_logistic_run import host_infer_method, host_infer_check_mode


def host_logistic_operation(model: PythonObject, fields: PythonObject, operation: String,
    source: PythonObject, context: PythonObject, error_context: PythonObject,
    public: Bool) raises -> PythonObject:
    var nk = host_rest_keys()
    # Same field/class-label admission and refusal order as the former
    # Logistic branch of host_inference_operation. No Python method is called.
    var labels = PythonObject(None)
    if py_contains(fields, nk[].k_classes_):
        labels = host_logistic_classes(py_item(fields, nk[].k_classes_), context)
    var bt = builtin_types()
    var keys = py_call(bt[].t_list, fields.keys())
    for i in range(len(keys)):  # driver-loop: admitted public model fields
        if String(keys[i]) != "classes_":
            classical_admit_value(fields[keys[i]], context)
    host_inference_scalar(py_get(fields, nk[].k__mojolearn_fitted, False), context, True)
    host_inference_scalar(py_get(fields, nk[].k__mojolearn_fitting, False), context, True)
    if py_contains(fields, nk[].k_n_features_in_):
        host_inference_scalar(py_item(fields, nk[].k_n_features_in_), context)
    if py_contains(fields, nk[].k_fit_intercept):
        host_inference_scalar(py_item(fields, nk[].k_fit_intercept), context, True)
    classical_require_fitted(model, False, host_infer_method(operation), error_context)  # RUN word
    var mode = py_get(fields, nk[].k_numeric_mode)
    var present = mode is not None
    host_infer_check_mode(present, present and py_type(mode) is bt[].t_str and String(mode) == "identical")  # RUN
    return host_logistic_inference(model, fields, labels, operation, source, context, public)
