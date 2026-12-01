# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Bayesian sampling family's entry (lane nf-mcmc, 2026-12-01): `x_bayes_call(op, args, context)`, registered by
bindings/_mojolearn_x_bayes_host.mojo. Every public operation of python/mojolearn/bayes.py is one call here; the
operation word picks the door (the samplers: bindings/bayes_mcmc_door.mojo; the convergence diagnostics:
bindings/bayes_diag_door.mojo). No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.bayes_mcmc_door import bayes_mcmc_run, bayes_get_samples, bayes_get_extra
from bindings.bayes_diag_door import bayes_diagnostic, bayes_summary

#: The operation words of `x_bayes_call(op, args, context)`; python/mojolearn/_bayes_door.py spells the same numbers.
comptime BAYES_OP_RUN = 0
comptime BAYES_OP_GET_SAMPLES = 1
comptime BAYES_OP_GET_EXTRA = 2
comptime BAYES_OP_RHAT = 3
comptime BAYES_OP_ESS = 4
comptime BAYES_OP_MCSE = 5
comptime BAYES_OP_SUMMARY = 6


def bayes_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a family error: the class its text names, once without the prefix (ValueError for a
    text that names none). The same mapping as the other family doors (bindings/survival_family_door.mojo)."""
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


def bayes_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word."""
    if op == BAYES_OP_RUN:
        return bayes_mcmc_run(args, context)
    if op == BAYES_OP_GET_SAMPLES:
        return bayes_get_samples(args, context)
    if op == BAYES_OP_GET_EXTRA:
        return bayes_get_extra(args, context)
    if op >= BAYES_OP_RHAT and op <= BAYES_OP_MCSE:
        return bayes_diagnostic(op - BAYES_OP_RHAT, args, context)
    if op == BAYES_OP_SUMMARY:
        return bayes_summary(args, context)
    raise Error("RuntimeError: unknown native bayes operation " + String(op))


def x_bayes_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_bayes_call(op, args, context)`: one public operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = bayes_call(op, args, context)
        return result.steal_data()
    except error:
        return bayes_python_error(error^)
