# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The statistics family's entry (lane stats-kit-2, 2026-11-29): `x_stats_call(op, args, context)`, registered by
bindings/_mojolearn_x_stats_host.mojo. Every public operation of python/mojolearn/_stats.py is one call here; the
operation word picks the function of bindings/stats_tests_native_door.mojo. Until lane stats-kit-2 these
operations were codes 40..47 of the preprocessing door (bindings/prep_owner_native_door.mojo), tested after its
older codes; they left it whole, so a preprocessing call does exactly the work it did before stats-kit-1.

`context` is the preprocessing glue's encode context (python/mojolearn/_stats_door.py hands it over): the tests'
x_prep programs run on the x_prep bindings it holds, the shared kernels of rank_genes_groups (x_prep/markers.mojo)
and the statistics units (x_prep/stats_tests.mojo). `device=` is admitted once per call, before any work, in the
shared words (providers/python/function_device_boundary_door.mojo), as the prep door admitted it. No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.prep_owner_route_unpack import prep_cpu_scope
from providers.python.function_device_boundary_door import function_device_admit
from bindings.stats_tests_native_door import (
    stats_rank_sum, stats_wilcoxon, stats_ttest_ind, stats_ttest_one, stats_t_ci, stats_fdr, stats_multipletests,
)

#: The operation words of `x_stats_call(op, args, context)`; python/mojolearn/_stats_door.py spells the same numbers.
comptime STATS_OP_MANNWHITNEYU = 0
comptime STATS_OP_RANKSUMS = 1
comptime STATS_OP_WILCOXON = 2
comptime STATS_OP_TTEST_IND = 3
comptime STATS_OP_TTEST_REL = 4
comptime STATS_OP_TTEST_1SAMP = 5
comptime STATS_OP_FDR = 6
comptime STATS_OP_MULTIPLETESTS = 7
comptime STATS_OP_T_CI = 8

#: The tests run on the x_prep device programs and on the family's CPU x_prep image (the prep door's words).
comptime _STATS_HAS_GPU = True
comptime _STATS_HAS_CPU = True


def _stats_names(op: Int) -> String:
    if op == STATS_OP_MANNWHITNEYU:
        return "mannwhitneyu"
    if op == STATS_OP_RANKSUMS:
        return "ranksums"
    if op == STATS_OP_WILCOXON:
        return "wilcoxon"
    if op == STATS_OP_TTEST_IND:
        return "ttest_ind"
    if op == STATS_OP_TTEST_REL:
        return "ttest_rel"
    if op == STATS_OP_TTEST_1SAMP:
        return "ttest_1samp"
    if op == STATS_OP_FDR:
        return "false_discovery_control"
    return "multipletests"


def _stats_context(word: PythonObject, op: Int, context: PythonObject) raises -> PythonObject:
    """UNPACK of `device=` (the prep door's `_function_context`, bindings/prep_owner_native_door.mojo): `context`
    itself for every value but an explicit "cpu" beside a GPU set, which runs in the family's CPU context
    (`prep_cpu_scope`). None costs one identity compare."""
    if word is None:
        return context
    # lane audit-devices (2026-11-29): the corrections are host-only by the recorded decision (lane stats-kit-2:
    # core/padjust64.mojo, the float64 final step; their identity lanes are declared one-sided), so device='gpu'
    # is refused by name for them, as Kaplan-Meier's is, instead of being admitted and run on the host
    var has_gpu = _STATS_HAS_GPU and op != STATS_OP_FDR and op != STATS_OP_MULTIPLETESTS
    var device = function_device_admit(word, _stats_names(op), has_gpu, _STATS_HAS_CPU, context,
                                       native_loaded_module("builtins"))
    if not device.host_beside:
        return context
    var run = prep_cpu_scope(context)
    # the CPU context beside a device set: its own NumPy cells
    classical_connect_numpy(run)
    return run


def stats_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a statistics error: the class its text names, once without the prefix (ValueError
    for a text that names none). The same mapping as the other family doors."""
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


def stats_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (small integers: one compare per word before it)."""
    if op == STATS_OP_T_CI:
        # an interval of a finished result: no program, no device word
        return stats_t_ci(args, context)
    var run = _stats_context(args[1], op, context)
    if op == STATS_OP_MANNWHITNEYU or op == STATS_OP_RANKSUMS:
        return stats_rank_sum(op == STATS_OP_MANNWHITNEYU, args, run)
    if op == STATS_OP_WILCOXON:
        return stats_wilcoxon(args, run)
    if op == STATS_OP_TTEST_IND:
        return stats_ttest_ind(args, run)
    if op == STATS_OP_TTEST_REL or op == STATS_OP_TTEST_1SAMP:
        return stats_ttest_one(op == STATS_OP_TTEST_REL, args, run)
    if op == STATS_OP_FDR:
        return stats_fdr(args, run)
    if op == STATS_OP_MULTIPLETESTS:
        return stats_multipletests(args, run)
    raise Error("RuntimeError: unknown native statistics operation " + String(op))


def x_stats_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_stats_call(op, args, context)`: one public statistics operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = stats_call(op, args, context)
        return result.steal_data()
    except error:
        return stats_python_error(error^)
