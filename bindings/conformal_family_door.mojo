# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal family's entry (lane nf-conformal, 2026-12-01): `x_conformal_call(op, args, context)`, registered by
the family's host binding `_mojolearn_x_conformal_host`. Every public operation of python/mojolearn/conformal.py and
python/mojolearn/_conformal_estimators.py is one call here; the operation word picks the door (the array-level
functions: bindings/conformal_array_door.mojo; the estimator wrappers: bindings/conformal_estimator_door.mojo).
No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.conformal_array_door import (
    conformal_split_interval, conformal_split_set, conformal_regression_coverage, conformal_regression_width,
    conformal_class_coverage, conformal_class_width, conformal_folds, conformal_cross_interval,
    conformal_cqr_interval, conformal_aci_interval,
)
from bindings.conformal_estimator_door import (
    scr_fit, scr_conformalize, scr_predict_interval, scr_predict, scc_fit, scc_conformalize, scc_predict_set,
    scc_predict, ccr_fit_conformalize, ccr_predict_interval, ccr_predict, cqr_fit, cqr_conformalize,
    cqr_predict_interval, cqr_predict,
)

#: The operation words of `x_conformal_call(op, args, context)`; python/mojolearn/_conformal_door.py spells the same
#: numbers (one literal table, read by the glue modules at import).
comptime CONF_OP_SPLIT_INTERVAL = 0
comptime CONF_OP_SPLIT_SET = 1
comptime CONF_OP_REG_COVERAGE = 2
comptime CONF_OP_REG_WIDTH = 3
comptime CONF_OP_CLASS_COVERAGE = 4
comptime CONF_OP_CLASS_WIDTH = 5
comptime CONF_OP_SCR_FIT = 6
comptime CONF_OP_SCR_CONFORMALIZE = 7
comptime CONF_OP_SCR_PREDICT_INTERVAL = 8
comptime CONF_OP_SCR_PREDICT = 9
comptime CONF_OP_SCC_FIT = 10
comptime CONF_OP_SCC_CONFORMALIZE = 11
comptime CONF_OP_SCC_PREDICT_SET = 12
comptime CONF_OP_SCC_PREDICT = 13
comptime CONF_OP_FOLDS = 14
comptime CONF_OP_CROSS_INTERVAL = 15
comptime CONF_OP_CCR_FIT_CONFORMALIZE = 16
comptime CONF_OP_CCR_PREDICT_INTERVAL = 17
comptime CONF_OP_CCR_PREDICT = 18
comptime CONF_OP_CQR_INTERVAL = 19
comptime CONF_OP_CQR_FIT = 20
comptime CONF_OP_CQR_CONFORMALIZE = 21
comptime CONF_OP_CQR_PREDICT_INTERVAL = 22
comptime CONF_OP_CQR_PREDICT = 23
comptime CONF_OP_ACI_INTERVAL = 24


def conformal_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a conformal error: the class its text names, once without the prefix (ValueError for
    a text that names none). The same mapping as the other family doors (bindings/survival_family_door.mojo)."""
    if String(error) == PYTHON_ERROR_PENDING:
        return optimizer_python_error(error^)
    if String(error).startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if String(error).startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"), ExceptionType("PyExc_NotImplementedError"))
    if String(error).startswith("AttributeError:"):
        return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
    if String(error).startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if String(error).startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def conformal_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (a range of small integers: one compare per word before it)."""
    if op == CONF_OP_SPLIT_INTERVAL:
        return conformal_split_interval(args, context)
    if op == CONF_OP_SPLIT_SET:
        return conformal_split_set(args, context)
    if op == CONF_OP_REG_COVERAGE:
        return conformal_regression_coverage(args, context)
    if op == CONF_OP_REG_WIDTH:
        return conformal_regression_width(args, context)
    if op == CONF_OP_CLASS_COVERAGE:
        return conformal_class_coverage(args, context)
    if op == CONF_OP_CLASS_WIDTH:
        return conformal_class_width(args, context)
    if op == CONF_OP_SCR_FIT:
        return scr_fit(args, context)
    if op == CONF_OP_SCR_CONFORMALIZE:
        return scr_conformalize(args, context)
    if op == CONF_OP_SCR_PREDICT_INTERVAL:
        return scr_predict_interval(args, context)
    if op == CONF_OP_SCR_PREDICT:
        return scr_predict(args, context)
    if op == CONF_OP_SCC_FIT:
        return scc_fit(args, context)
    if op == CONF_OP_SCC_CONFORMALIZE:
        return scc_conformalize(args, context)
    if op == CONF_OP_SCC_PREDICT_SET:
        return scc_predict_set(args, context)
    if op == CONF_OP_SCC_PREDICT:
        return scc_predict(args, context)
    if op == CONF_OP_FOLDS:
        return conformal_folds(args, context)
    if op == CONF_OP_CROSS_INTERVAL:
        return conformal_cross_interval(args, context)
    if op == CONF_OP_CCR_FIT_CONFORMALIZE:
        return ccr_fit_conformalize(args, context)
    if op == CONF_OP_CCR_PREDICT_INTERVAL:
        return ccr_predict_interval(args, context)
    if op == CONF_OP_CCR_PREDICT:
        return ccr_predict(args, context)
    if op == CONF_OP_CQR_INTERVAL:
        return conformal_cqr_interval(args, context)
    if op == CONF_OP_CQR_FIT:
        return cqr_fit(args, context)
    if op == CONF_OP_CQR_CONFORMALIZE:
        return cqr_conformalize(args, context)
    if op == CONF_OP_CQR_PREDICT_INTERVAL:
        return cqr_predict_interval(args, context)
    if op == CONF_OP_CQR_PREDICT:
        return cqr_predict(args, context)
    if op == CONF_OP_ACI_INTERVAL:
        return conformal_aci_interval(args, context)
    raise Error("RuntimeError: unknown native conformal operation " + String(op))


def x_conformal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_conformal_call(op, args, context)`: one public conformal operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = conformal_call(op, args, context)
        return result.steal_data()
    except error:
        return conformal_python_error(error^)
