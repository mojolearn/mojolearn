# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Bayesian sampling family's entry (lane nf-mcmc, 2026-12-01): `x_bayes_call(op, args, context)`, registered by
bindings/_mojolearn_x_bayes_host.mojo. Every public operation of python/mojolearn/bayes.py is one call here; the
operation word picks the door (the samplers: bindings/bayes_mcmc_door.mojo; the convergence diagnostics:
bindings/bayes_diag_door.mojo). No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.bayes_mcmc_door import bayes_mcmc_run, bayes_get_samples, bayes_get_extra
from bindings.bayes_diag_door import bayes_diagnostic, bayes_summary

#: The classes the bayes ladder raised before the B3 conversion (a pending caller exception restored; these;
#: else ValueError): bindings/py_error_raise.mojo.
comptime _BAYES_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME

#: The operation words of `x_bayes_call(op, args, context)`; bindings/mojolearn/_bayes_door.py spells the same numbers.
comptime BAYES_OP_RUN = 0
comptime BAYES_OP_GET_SAMPLES = 1
comptime BAYES_OP_GET_EXTRA = 2
comptime BAYES_OP_RHAT = 3
comptime BAYES_OP_ESS = 4
comptime BAYES_OP_MCSE = 5
comptime BAYES_OP_SUMMARY = 6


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
        return native_error_raise(error, _BAYES_ERRORS)
