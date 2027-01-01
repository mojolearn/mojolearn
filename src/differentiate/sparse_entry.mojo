# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF group_columns AND OF sparse_jacobian ADMITS, in the request of differentiate/differentiate_entry.mojo (its operations 7 and 8):

  addresses  0 x, 1 args (float64; a session's float32 tensor on the device), 2 the pattern (float32), 3 the groups (int32)
  ints       those arrays' ranks, extents and dtypes as there; 56 f's handle

One launch a stage (differentiate/sparse_run.mojo). Python-free; no state; once per call."""
from autograd.program_literals import ProgramLiterals
from core.device_lent import LentAnswers
from core.fn_f5_shared import F5IntPtr, f5_addr, f5_count, f5_field, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_F64, MEMBER_I32, member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.device_write import on_device
from differentiate.admit import I_DTYPE, I_F, dq_array, dq_shape
from differentiate.call import DqArray
from differentiate.sparse_run import SjCall, sj_run_device, sj_run_host
from optimize.points_asked_plan import points_is_asked, points_plan
from optimize.program_work import program_work
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

comptime _A_X = 0
comptime _A_ARGS = 1
comptime _A_PATTERN = 2
comptime _A_GROUPS = 3
comptime _MOST = 2147483647
comptime _MOST_COLUMNS = 46340  # (the colouring's bits are addressed by 32-bit counts)


def _words(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> DqArray:
    """Array k of 32-bit numbers where it lies."""
    if a[unsafe_offset=k] == 0:
        return DqArray(0, 0, 0)
    return DqArray(a[unsafe_offset=k], f5_count(dq_shape(q, k)), 1 if on_device(q[unsafe_offset=I_DTYPE + k]) else 0)


def _pattern(a: F5IntPtr, q: F5IntPtr, name: String, where: String) raises -> List[Int]:
    """The pattern's two extents."""
    if a[unsafe_offset=_A_PATTERN] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")
    var shape = dq_shape(q, _A_PATTERN)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise Error("ValueError: " + where + ": " + name + " is a matrix, a row a value and a column a variable, got the shape " + f5_shape_text(shape))
    if shape[1] > _MOST_COLUMNS or shape[0] > _MOST // shape[1]:
        raise Error("ValueError: " + where + ": " + name + " has more than 46340 columns or 2147483647 entries")
    return shape^


def _answer(mut there: LentAnswers, mut fields: List[ResultArray], name: String, dtype: Int, shape: List[Int]) raises -> Int:
    """One answer's words: on the device where the call was lent an array, else a field of the RESULT."""
    if there.there:
        return there.make(name.copy(), dtype, shape, f5_count(shape) * member_dtype_bytes(dtype), 0)
    fields.append(f5_field(name.copy(), dtype, shape, False))
    return f5_addr(fields[len(fields) - 1])


def _run(call: SjCall) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        sj_run_host(call)
    else:
        sj_run_device(call)


def group_columns_answer(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """group_columns(A)."""
    var shape = _pattern(a, q, String("A"), String("mojolearn.differentiate.group_columns"))
    var call = SjCall(shape[0], shape[1], _words(a, q, _A_PATTERN), DqArray(0, 0, 0))
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.groups = _answer(there, fields, String("groups"), MEMBER_I32, [shape[1]])
    _run(call)
    there.give_into(fields)
    f5_mint(fields^, result)


def sparse_jacobian_answer(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """sparse_jacobian(f, x, sparsity, args, groups)."""
    var where = String("mojolearn.differentiate.sparse_jacobian")
    if a[unsafe_offset=_A_X] == 0:
        raise Error("TypeError: " + where + ": x is required")
    if q[unsafe_offset=I_F] == 0:
        raise Error("TypeError: " + where + ": give f, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
    var shape = _pattern(a, q, String("sparsity"), where)
    var wide = ProgramLiterals()
    var plan = points_plan(q[unsafe_offset=I_F], where, "f must be a mojolearn.optimize.UserObjective", wide, 1)
    if points_is_asked(plan):
        raise Error("ValueError: " + where + ": the program of f calls functions of the library, which give their derivative by a pull, a row of the "
                    + "Jacobian at a time, and have no sweep along a sum of columns: differentiate.jacobian and check_gradient take such a program")
    var d = um_plan_header(plan, UH_D)
    var m = um_plan_header(plan, UH_OUTN)
    var x_shape = dq_shape(q, _A_X)
    var x = dq_array(a, q, _A_X)
    var args = dq_array(a, q, _A_ARGS)
    var given = _words(a, q, _A_GROUPS)
    if len(x_shape) != 1 or x.words != shape[1] or m != shape[0]:
        raise Error("ValueError: " + where + ": x is a vector and sparsity has a row a value of the program, " + String(m) + ", and a column a number of x, "
                    + "got x of the shape " + f5_shape_text(x_shape) + " and sparsity of " + f5_shape_text(shape))
    if d != x.words + args.words:
        raise Error("ValueError: " + where + ": the program of f takes " + String(d) + " numbers; x holds " + String(x.words) + " and args "
                    + String(args.words))
    if given.at != 0 and given.words != shape[1]:
        raise Error("ValueError: " + where + ": groups holds a number a column of sparsity, " + String(shape[1]) + ", got " + String(given.words))
    var call = SjCall(m, shape[1], _words(a, q, _A_PATTERN), given)
    call.programmed(d, um_plan_header(plan, UH_SLOTS), x, args, um_widen_plan(plan, wide), program_work(plan) + d)
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.fun = _answer(there, fields, String("fun"), MEMBER_F64, [m])
    call.jac = _answer(there, fields, String("jac"), MEMBER_F64, [m, shape[1]])
    call.groups = _answer(there, fields, String("groups"), MEMBER_I32, [shape[1]])
    _run(call)
    there.give_into(fields)
    f5_mint(fields^, result)
