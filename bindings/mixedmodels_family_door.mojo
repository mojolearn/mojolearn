# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# CPU ONLY, BY DESIGN (coverage round, lane cov-nf-b, 2026-12-01). The mixed-models fits run on the host cores in
# float64 and have no device kernel: GEE is a few Fisher-scoring steps over small per-group p x p blocks, MixedLM
# and MixedGLM are a Nelder-Mead search (sequential by nature: each trial point depends on the last objective)
# whose every objective is a per-group fold already split across the host cores (host_parallelize, a fixed tree
# fold). A device column would pay a launch and a download per objective evaluation and needs float64 on the
# device, which Metal has not (tools/metal_float64_lint.py). `device="gpu"` is refused by name in the doors; the
# verify lanes (tools/identity_lanes/mixedmodels.py) are one-sided and say so.
"""The mixed-models family's entry (lane nf-mixed, 2026-12-01): `x_mixedmodels_call(op, args, context)`, registered
by bindings/_mojolearn_x_mixedmodels_host.mojo. Every public operation of python/mojolearn/mixedmodels.py is one
call here; the operation word picks the door (GEE: bindings/mixedmodels_gee_door.mojo; the linear and generalized
mixed models: bindings/mixedmodels_lmm_door.mojo; the result reads: bindings/mixedmodels_results_door.mojo).
No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.mixedmodels_gee_door import mm_gee_fit
from bindings.mixedmodels_lmm_door import mm_lmm_fit, mm_glmm_fit
from bindings.mixedmodels_results_door import mm_conf_int, mm_predict

#: The operation words of `x_mixedmodels_call(op, args, context)`; python/mojolearn/_mixedmodels_door.py spells the
#: same numbers.
comptime MM_OP_GEE_FIT = 0
comptime MM_OP_LMM_FIT = 1
comptime MM_OP_GLMM_FIT = 2
comptime MM_OP_CONF_INT = 3
comptime MM_OP_PREDICT = 4


def mixedmodels_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a mixed-models error: the class its text names, once without the prefix (ValueError
    for a text that names none); the same mapping as the other family doors (bindings/survival_family_door.mojo)."""
    if String(error) == PYTHON_ERROR_PENDING:
        return optimizer_python_error(error^)
    if String(error).startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if String(error).startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    if String(error).startswith("AttributeError:"):
        return raise_python_exception(error_without_class(error, "AttributeError"),
                                      ExceptionType("PyExc_AttributeError"))
    if String(error).startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if String(error).startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def mixedmodels_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word."""
    if op == MM_OP_GEE_FIT:
        return mm_gee_fit(args, context)
    if op == MM_OP_LMM_FIT:
        return mm_lmm_fit(args, context)
    if op == MM_OP_GLMM_FIT:
        return mm_glmm_fit(args, context)
    if op == MM_OP_CONF_INT:
        return mm_conf_int(args, context)
    if op == MM_OP_PREDICT:
        return mm_predict(args, context)
    raise Error("RuntimeError: unknown native mixed-models operation " + String(op))


def x_mixedmodels_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_mixedmodels_call(op, args, context)`: one public mixed-models operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = mixedmodels_call(op, args, context)
        return result.steal_data()
    except error:
        return mixedmodels_python_error(error^)
