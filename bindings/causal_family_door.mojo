# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's entry (lane nf-causal, 2026-12-01): `x_causal_call(op, args, context)`, registered by
bindings/_mojolearn_x_causal_host.mojo. Every public operation of python/mojolearn/causal.py is one call here; the
operation word picks the door (propensity, trimming, overlap, IPW and the interval helper:
bindings/causal_ipw_door.mojo; the doubly robust learner: bindings/causal_dr_door.mojo; matching:
bindings/causal_match_door.mojo; the meta-learners and the uplift curves: bindings/causal_uplift_door.mojo).
No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.causal_ipw_door import (
    causal_propensity_fit, causal_propensity_predict, causal_trim, causal_overlap, causal_ipw_fit, causal_interval,
)
from bindings.causal_dr_door import causal_dr_fit, causal_dr_effect
from bindings.causal_match_door import causal_match
from bindings.causal_uplift_door import causal_meta_fit, causal_meta_effect, causal_uplift_curve, causal_uplift_score

#: The operation words of `x_causal_call(op, args, context)`; python/mojolearn/_causal_door.py spells the same
#: numbers.
comptime CAUSAL_OP_PROPENSITY_FIT = 0
comptime CAUSAL_OP_PROPENSITY_PREDICT = 1
comptime CAUSAL_OP_TRIM = 2
comptime CAUSAL_OP_OVERLAP = 3
comptime CAUSAL_OP_IPW_FIT = 4
comptime CAUSAL_OP_INTERVAL = 5
comptime CAUSAL_OP_DR_FIT = 6
comptime CAUSAL_OP_DR_EFFECT = 7
comptime CAUSAL_OP_MATCH = 8
comptime CAUSAL_OP_META_FIT = 9
comptime CAUSAL_OP_META_EFFECT = 10
comptime CAUSAL_OP_UPLIFT_CURVE = 11
comptime CAUSAL_OP_UPLIFT_SCORE = 12


def causal_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a causal error: the class its text names, once without the prefix (ValueError for a
    text that names none). The same mapping as the survival family's door."""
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


def causal_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (one compare per word before it)."""
    if op == CAUSAL_OP_PROPENSITY_FIT:
        return causal_propensity_fit(args, context)
    if op == CAUSAL_OP_PROPENSITY_PREDICT:
        return causal_propensity_predict(args, context)
    if op == CAUSAL_OP_TRIM:
        return causal_trim(args, context)
    if op == CAUSAL_OP_OVERLAP:
        return causal_overlap(args, context)
    if op == CAUSAL_OP_IPW_FIT:
        return causal_ipw_fit(args, context)
    if op == CAUSAL_OP_INTERVAL:
        return causal_interval(args, context)
    if op == CAUSAL_OP_DR_FIT:
        return causal_dr_fit(args, context)
    if op == CAUSAL_OP_DR_EFFECT:
        return causal_dr_effect(args, context)
    if op == CAUSAL_OP_MATCH:
        return causal_match(args, context)
    if op == CAUSAL_OP_META_FIT:
        return causal_meta_fit(args, context)
    if op == CAUSAL_OP_META_EFFECT:
        return causal_meta_effect(args, context)
    if op == CAUSAL_OP_UPLIFT_CURVE:
        return causal_uplift_curve(args, context)
    if op == CAUSAL_OP_UPLIFT_SCORE:
        return causal_uplift_score(args, context)
    raise Error("RuntimeError: unknown native causal operation " + String(op))


def x_causal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_causal_call(op, args, context)`: one public causal operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = causal_call(op, args, context)
        return result.steal_data()
    except error:
        return causal_python_error(error^)
