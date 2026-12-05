# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival family's entry (lane survival-2, 2026-11-29): `x_survival_call(op, args, context)`, registered by
bindings/_mojolearn_x_survival_host.mojo. Every public survival operation of python/mojolearn/_survival*.py is one
call here; the operation word picks the door (Kaplan-Meier and log-rank: bindings/survival_native_door.mojo; Cox:
bindings/survival_cox_door.mojo; the metrics: bindings/survival_metrics_door.mojo). Until lane survival-2 these
operations were four codes of the preprocessing door (bindings/prep_owner_native_door.mojo), tested after its older
codes; they left it whole, so a preprocessing call does exactly the work it did before survival-1. No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.survival_native_door import survival_km_fit, survival_km_at, survival_logrank, survival_logrank_two
from bindings.survival_cox_door import survival_cox_call
from bindings.survival_metrics_door import survival_metrics_call

#: The classes the survival ladder raised before the B3 conversion (a pending caller exception restored; these;
#: else ValueError): bindings/py_error_raise.mojo.
comptime _SURVIVAL_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME

#: The operation words of `x_survival_call(op, args, context)`; bindings/mojolearn/_survival_ops.py spells the same
#: numbers (one literal table, read by the glue modules at import).
comptime SURV_OP_KM_FIT = 0
comptime SURV_OP_KM_AT = 1
comptime SURV_OP_LOGRANK = 2
comptime SURV_OP_LOGRANK_TWO = 3
comptime SURV_OP_COX_FIT = 4
comptime SURV_OP_COX_PREDICT = 5
comptime SURV_OP_CONCORDANCE = 6
comptime SURV_OP_CONCORDANCE_IPCW = 7
comptime SURV_OP_CUMULATIVE_DYNAMIC_AUC = 8
comptime SURV_OP_BRIER = 9
comptime SURV_OP_INTEGRATED_BRIER = 10
comptime SURV_OP_LAST = 10


def survival_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (a range of small integers: one compare per word before it)."""
    if op == SURV_OP_KM_FIT:
        return survival_km_fit(args, context)
    if op == SURV_OP_KM_AT:
        return survival_km_at(args, context)
    if op == SURV_OP_LOGRANK:
        return survival_logrank(args, context)
    if op == SURV_OP_LOGRANK_TWO:
        return survival_logrank_two(args, context)
    if op >= SURV_OP_COX_FIT and op <= SURV_OP_COX_PREDICT:
        return survival_cox_call(op, args, context)
    if op >= SURV_OP_CONCORDANCE and op <= SURV_OP_LAST:
        return survival_metrics_call(op, args, context)
    raise Error("RuntimeError: unknown native survival operation " + String(op))


def x_survival_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_survival_call(op, args, context)`: one public survival operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = survival_call(op, args, context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _SURVIVAL_ERRORS)
