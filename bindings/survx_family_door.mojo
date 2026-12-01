# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# TWO COLUMNS (GPU-gap round, lane cov-nf-b, 2026-12-01; replaces the coverage round's CPU-only note). Every survx
# body that writes a published word runs on the host cores and on the device from ONE source: the reads
# (survx/reads.mojo, one row per thread) and the AFT fit's row terms (survx/aft_body.mojo) over binary64 words
# (core/d64_words.mojo: the native double on the host, core/soft_f64.mojo in a kernel, so Metal needs no float64
# unit), run by the family's GPU image `_mojolearn_x_survx` (survx/survx_device.mojo); the Cox steps of the
# Fine-Gray and cause-specific fits are the survival family's Cox model on its GPU image. LEFT ON THE HOST, owed
# (survx/REGISTRATION.md "GPU-gap round"): the Aalen-Johansen fit (its device="gpu" is refused by name until it has
# its kernels), the Fine-Gray row expansion before the Cox fit, and each AFT fit's prepare (moments, standardizing,
# log times, start sums, timeline) and the P x P Newton algebra (the documented host step of the Cox pattern).
"""The survx family's entry (lane nf-survx, 2026-12-01): `x_survx_call(op, args, context)`, registered by
bindings/_mojolearn_x_survx_host.mojo. Every public survx operation of python/mojolearn/survx.py is one call here;
the operation word picks the door (Aalen-Johansen: bindings/survx_aj_door.mojo; Fine-Gray and cause-specific Cox:
bindings/survx_cr_door.mojo; the accelerated failure time models: bindings/survx_aft_door.mojo). No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.survx_aj_door import survx_aj_fit, survx_aj_at
from bindings.survx_cr_door import survx_fg_fit, survx_fg_predict, survx_cs_fit, survx_cs_predict
from bindings.survx_aft_door import survx_aft_fit, survx_aft_predict

#: The operation words of `x_survx_call(op, args, context)`; python/mojolearn/_survx_door.py spells the same numbers.
comptime SURVX_OP_AJ_FIT = 0
comptime SURVX_OP_AJ_AT = 1
comptime SURVX_OP_FG_FIT = 2
comptime SURVX_OP_FG_PREDICT = 3
comptime SURVX_OP_CS_FIT = 4
comptime SURVX_OP_CS_PREDICT = 5
comptime SURVX_OP_AFT_FIT = 6
comptime SURVX_OP_AFT_PREDICT = 7


def survx_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a survx error: the class its text names, once without the prefix (ValueError for a
    text that names none); the mapping of the survival family's entry (bindings/survival_family_door.mojo)."""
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


def survx_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (a range of small integers: one compare per word before it)."""
    if op == SURVX_OP_AJ_FIT:
        return survx_aj_fit(args, context)
    if op == SURVX_OP_AJ_AT:
        return survx_aj_at(args, context)
    if op == SURVX_OP_FG_FIT:
        return survx_fg_fit(args, context)
    if op == SURVX_OP_FG_PREDICT:
        return survx_fg_predict(args, context)
    if op == SURVX_OP_CS_FIT:
        return survx_cs_fit(args, context)
    if op == SURVX_OP_CS_PREDICT:
        return survx_cs_predict(args, context)
    if op == SURVX_OP_AFT_FIT:
        return survx_aft_fit(args, context)
    if op == SURVX_OP_AFT_PREDICT:
        return survx_aft_predict(args, context)
    raise Error("RuntimeError: unknown native survx operation " + String(op))


def x_survx_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_survx_call(op, args, context)`: one public survx operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = survx_call(op, args, context)
        return result.steal_data()
    except error:
        return survx_python_error(error^)
