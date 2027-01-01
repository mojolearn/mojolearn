# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.differentiate behind the C interface: the table "mojolearn.differentiate.functions.v1" (core/schema/functions/differentiate.json).

  1 derivative       scipy.differentiate's: f' of a function of one variable, element by element
  2 jacobian         of a function of several
  3 hessian
  4 check_gradient   the Jacobian that the program's own derivative rules give beside the numerical one, and their difference
  5 difference_vjp   the gradient, in x and args, of a number whose gradient in one of the first three answers is given
  6 propagate        the mean and the covariance of a program's answer at uncertain inputs (differentiate/propagate_entry.mojo: its own request)
  7 group_columns    the columns of a sparse Jacobian in groups that share no row (differentiate/sparse_entry.mojo: its own request)
  8 sparse_jacobian  the program's own Jacobian of a known pattern, a sweep a group (the same file)
  9 precision_plan   the number format that can hold each of some tensors within an error of the answer (differentiate/precision_entry.mojo: its own request)
  10 hold_formats    the tensors with their numbers in such formats (the same file)

f is a UserObjective over a saved mojolearn.ops program; no Python function is called.

THE REQUEST (addresses, ints, floats; read by differentiate/admit.mojo):
  addresses 0 x, 1 args, 2 initial_step, 3 step_direction (float64; a session's float32 tensor on the device), 4 the given gradient (float32),
            5 the values and 6 the keys of tolerances
  ints      k array k's rank, 8 + 8 k .. its extents, 48 + k its dtype word; 56 f's handle; 57 maxiter; 58 order; 59 preserve_shape; 60 of
            (0 derivative, 1 jacobian, 2 hessian); 61, 62 the count and the keys' bytes of tolerances; 63 check_gradient's mode (0 reverse, 1 forward)
  floats    0 step_factor; 1 atol, 2 rtol of check_gradient's agrees

ON THE DEVICE a call is one launch of its iterations (differentiate/run_device.mojo); of a call that was lent an array every answer stays there.
Python-free; no state; each function of this file once per call."""
from core.device_lent import LentAnswers
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8, member_dtype_bytes
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from differentiate.admit import (
    A_ARGS, A_GIVEN, A_STEP, A_X, F_ATOL, F_RTOL, I_OF, I_PRESERVE, DqSettings, dq_admit, dq_low_rtol, dq_shape,
)
from differentiate.call import JOB_ANSWER, JOB_CHECK, JOB_PULL, DqArray, DqCall
from differentiate.precision_entry import hold_formats_answer, precision_plan_answer
from differentiate.propagate_entry import propagate_answer
from differentiate.run_device import dq_run_device
from differentiate.run_host import dq_run_host
from differentiate.sparse_entry import group_columns_answer, sparse_jacobian_answer
from differentiate.words import DK_ELEMENTS, DK_HESSIAN, DK_JACOBIAN

comptime DQ_FN_ABI = "mojolearn.differentiate.functions.v1"
comptime DQ_FN_DERIVATIVE = 1
comptime DQ_FN_JACOBIAN = 2
comptime DQ_FN_HESSIAN = 3
comptime DQ_FN_CHECK = 4
comptime DQ_FN_VJP = 5
comptime DQ_FN_PROPAGATE = 6
comptime DQ_FN_GROUPS = 7
comptime DQ_FN_SPARSE = 8
comptime DQ_FN_PLAN = 9
comptime DQ_FN_HOLD = 10
comptime DQ_FN_OPERATION_COUNT = 11  # one past the highest code
comptime DQ_FN_OPERATIONS = "1 derivative -;2 jacobian -;3 hessian -;4 check_gradient -;5 difference_vjp -;6 propagate -;7 group_columns -;8 sparse_jacobian -;9 precision_plan -;10 hold_formats -"
comptime DQ_FN_ADDRESSES = 7
comptime DQ_FN_INTS = 64
comptime DQ_FN_FLOATS = 3


def _run(mut call: DqCall) raises:
    """The call on this library's column, with the defaults SciPy gives the two steps where the caller gave none."""
    if call.step.words == 0:
        call.step = DqArray(Int(call.own_step.unsafe_ptr()), 1, 0)
    if call.side.words == 0:
        call.side = DqArray(Int(call.own_side.unsafe_ptr()), 1, 0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dq_run_host(call)
    else:
        dq_run_device(call)
    _ = len(call.own_step)
    _ = len(call.own_side)


def _answer(mut there: LentAnswers, mut fields: List[ResultArray], name: String, dtype: Int, shape: List[Int]) raises -> Int:
    """One answer's words: on the device where the call was lent an array, else a field of the RESULT."""
    if there.there:
        return there.make(name.copy(), dtype, shape, f5_count(shape) * member_dtype_bytes(dtype), 0)
    fields.append(f5_field(name.copy(), dtype, shape, False))
    return f5_addr(fields[len(fields) - 1])


def _derivative(asked: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """derivative, jacobian or hessian."""
    var where = String("mojolearn.differentiate.") + ("derivative" if asked == DK_ELEMENTS else ("jacobian" if asked == DK_JACOBIAN else "hessian"))
    var settings = DqSettings(a, q, f, where)
    var shape = List[Int]()
    var call = dq_admit(asked, JOB_ANSWER, a, q, f, settings, where, shape)
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.success = _answer(there, fields, "success", MEMBER_U8, shape)
    call.status = _answer(there, fields, "status", MEMBER_I32, shape)
    call.df = _answer(there, fields, String("ddf") if asked == DK_HESSIAN else String("df"), MEMBER_F64, shape)
    call.error = _answer(there, fields, "error", MEMBER_F64, shape)
    if asked != DK_HESSIAN:  # (SciPy answers no iterations of a Hessian: they would be the outer ones alone)
        call.nit = _answer(there, fields, "nit", MEMBER_I32, shape)
    call.nfev = _answer(there, fields, "nfev", MEMBER_I32, shape)
    if asked == DK_ELEMENTS:
        call.given_x = _answer(there, fields, "x", MEMBER_F64, shape)
    _run(call)
    there.give_into(fields)
    if asked == DK_HESSIAN and dq_low_rtol(settings.rtol):
        var texts: List[String] = [
            String("The specified `rtol=") + String(settings.rtol) + "`, but error estimates are likely to be unreliable when `rtol < 2.220446049250313e-14`."
        ]
        result_notices_append(fields, texts, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_RUNTIME))
    f5_mint(fields^, result)


def _check(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """check_gradient."""
    var where = String("mojolearn.differentiate.check_gradient")
    var settings = DqSettings(a, q, f, where)
    if not (f[unsafe_offset=F_ATOL] >= 0.0) or not (f[unsafe_offset=F_RTOL] >= 0.0):
        raise Error("ValueError: " + where + ": atol and rtol must be non-negative numbers")
    var shape = List[Int]()
    var call = dq_admit(DK_JACOBIAN, JOB_CHECK, a, q, f, settings, where, shape)
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.agrees = _answer(there, fields, "agrees", MEMBER_U8, shape)
    call.apart = _answer(there, fields, "difference", MEMBER_F64, shape)
    call.exact = _answer(there, fields, "autodiff", MEMBER_F64, shape)
    call.df = _answer(there, fields, "df", MEMBER_F64, shape)
    call.error = _answer(there, fields, "error", MEMBER_F64, shape)
    call.status = _answer(there, fields, "status", MEMBER_I32, shape)
    call.success = _answer(there, fields, "success", MEMBER_U8, shape)
    call.nit = _answer(there, fields, "nit", MEMBER_I32, shape)
    call.nfev = _answer(there, fields, "nfev", MEMBER_I32, shape)
    _run(call)
    there.give_into(fields)
    f5_mint(fields^, result)


def _one_shape(own: List[Int], wanted: List[Int]) -> Bool:
    """Whether a gradient has its answer's shape; one number may be given as a number or as a vector of one."""
    if f5_count(own) == 1 and f5_count(wanted) == 1:
        return True
    if len(own) != len(wanted):
        return False
    for k in range(len(own)):  # small-loop(the axes)
        if own[k] != wanted[k]:
            return False
    return True


def _pull(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """difference_vjp."""
    var where = String("mojolearn.differentiate.difference_vjp")
    var settings = DqSettings(a, q, f, where)
    var which = q[unsafe_offset=I_OF]
    var asked = DK_ELEMENTS if which == 0 else (DK_JACOBIAN if which == 1 else DK_HESSIAN)
    if asked != DK_HESSIAN and (settings.given or settings.maxiter != 10 or settings.half != 4 or settings.factor != 2.0
                                or a[unsafe_offset=A_STEP] != 0):
        raise Error("ValueError: " + where + ": tolerances, maxiter, order, initial_step and step_factor belong to of='hessian': the gradient of a "
                    + "derivative or of a Jacobian is formed from the program's exact second derivatives, with no step")
    if asked != DK_ELEMENTS and q[unsafe_offset=I_PRESERVE] != 0:
        raise Error("ValueError: " + where + ": preserve_shape belongs to of='derivative'")
    if a[unsafe_offset=A_GIVEN] == 0:
        raise Error("TypeError: " + where + ": grad is required")
    var shape = List[Int]()
    var call = dq_admit(asked, JOB_PULL, a, q, f, settings, where, shape)
    var given = dq_shape(q, A_GIVEN)
    if not _one_shape(given, shape):
        raise Error("ValueError: " + where + ": grad has the shape of the answer it is the gradient in, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(given))
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.x_bar = _answer(there, fields, "grad_x", MEMBER_F32, dq_shape(q, A_X))
    if call.args.words > 0:
        call.args_bar = _answer(there, fields, "grad_args", MEMBER_F32, dq_shape(q, A_ARGS))
    _run(call)
    there.give_into(fields)
    f5_mint(fields^, result)


def differentiate_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                              sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.differentiate.functions.v1" (module note)."""
    try:
        if na != DQ_FN_ADDRESSES or np != DQ_FN_INTS or nf != DQ_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn differentiate entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == DQ_FN_DERIVATIVE:
            _derivative(DK_ELEMENTS, a, q, f, result)
        elif operation == DQ_FN_JACOBIAN:
            _derivative(DK_JACOBIAN, a, q, f, result)
        elif operation == DQ_FN_HESSIAN:
            _derivative(DK_HESSIAN, a, q, f, result)
        elif operation == DQ_FN_CHECK:
            _check(a, q, f, result)
        elif operation == DQ_FN_VJP:
            _pull(a, q, f, result)
        elif operation == DQ_FN_PROPAGATE:
            propagate_answer(a, q, f, result)
        elif operation == DQ_FN_GROUPS:
            group_columns_answer(a, q, result)
        elif operation == DQ_FN_SPARSE:
            sparse_jacobian_answer(a, q, result)
        elif operation == DQ_FN_PLAN:
            precision_plan_answer(a, q, f, result)
        elif operation == DQ_FN_HOLD:
            hold_formats_answer(a, q, result)
        else:
            raise Error("RuntimeError: mojolearn differentiate entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
