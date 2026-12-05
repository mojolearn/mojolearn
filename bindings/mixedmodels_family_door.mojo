# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# DEVICE AND HOST (GPU-gap round, lane cov-nf-b, 2026-12-01). Every fit (GEE, MixedLM, MixedGLM) and every read
# (conf_int, predict) runs on both columns from one word body each (mixedmodels/*_words.mojo over core/d64_words.mojo
# float64 words; the device image `_mojolearn_x_mixedmodels`, the host image `_mojolearn_x_mixedmodels_host`; the
# door picks the image per call from the model's `device`). The Nelder-Mead decisions are the driver loop of both
# columns; cov_params is a stored array (no arithmetic); the coefficient table (bse, tvalues, pvalues) and llf / aic
# / bic are the door's PACK, the same code for either column.
"""The mixed-models family's entry (lane nf-mixed, 2026-12-01): `x_mixedmodels_call(op, args, context)`, registered
by bindings/_mojolearn_x_mixedmodels_host.mojo. Every public operation of python/mojolearn/mixedmodels.py is one
call here; the operation word picks the door (GEE: bindings/mixedmodels_gee_door.mojo; the linear and generalized
mixed models: bindings/mixedmodels_lmm_door.mojo; the result reads: bindings/mixedmodels_results_door.mojo).
No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.mixedmodels_gee_door import mm_gee_fit
from bindings.mixedmodels_lmm_door import mm_lmm_fit, mm_glmm_fit
from bindings.mixedmodels_results_door import mm_conf_int, mm_predict
from bindings.family_python_error_pack import family_python_error as mixedmodels_python_error  # the one body

#: The operation words of `x_mixedmodels_call(op, args, context)`; bindings/mojolearn/_mixedmodels_door.py spells the
#: same numbers.
comptime MM_OP_GEE_FIT = 0
comptime MM_OP_LMM_FIT = 1
comptime MM_OP_GLMM_FIT = 2
comptime MM_OP_CONF_INT = 3
comptime MM_OP_PREDICT = 4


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
