# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF propagate ADMITS, in the request of differentiate/differentiate_entry.mojo (its operation 6):

  addresses  0 mean, 1 args, 2 cov (float64; a session's float32 tensor on the device)
  ints       those arrays' ranks, extents and dtypes as there; 56 f's handle; 57 the method (propagate_body.mojo PM_*); 58 size; 59 seed
  floats     0 alpha, 1 beta, 2 kappa

One launch a stage (differentiate/propagate_run.mojo); no number of a lent array is read here. Python-free; no state; once per call."""
from std.math import sqrt
from autograd.program_literals import ProgramLiterals
from core.d64_words import dw
from core.device_lent import LentAnswers
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from differentiate.admit import I_F, dq_array, dq_shape
from differentiate.propagate_body import (
    PG_D, PG_LEN, PG_M, PG_METHOD, PG_N, PG_P, PG_PLAN, PG_SLOTS, PM_LINEAR, PM_MONTE_CARLO, PM_UNSCENTED, PN_COV, PN_COV_0, PN_HEAD, PN_MEAN,
    PN_MEAN_0, PN_REACH, PN_SEED,
)
from differentiate.propagate_run import PgCall, pg_run_device, pg_run_host
from optimize.points_asked_plan import points_is_asked, points_place, points_plan
from optimize.program_work import program_work
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

comptime _A_MEAN = 0
comptime _A_ARGS = 1
comptime _A_COV = 2
comptime _I_METHOD = 57
comptime _I_SIZE = 58
comptime _I_SEED = 59
comptime _MOST = 2147483647
comptime _WHERE = "mojolearn.differentiate.propagate"


def _weights(method: Int, n: Int, size: Int, seed: Int, f: F5FloatPtr) raises -> List[UInt64]:
    """The call's numbers before the plan (propagate_body.mojo PN_*)."""
    var numbers = List[UInt64](length=PN_HEAD, fill=UInt64(0))
    if method == PM_MONTE_CARLO:
        var each = 1.0 / Float64(size)
        var spread = 1.0 / Float64(size - 1)
        numbers[PN_MEAN_0] = dw(each)
        numbers[PN_MEAN] = dw(each)
        numbers[PN_COV_0] = dw(spread)
        numbers[PN_COV] = dw(spread)
        numbers[PN_SEED] = UInt64(seed)
    elif method == PM_UNSCENTED:
        var alpha = f[unsafe_offset=0]
        var reach = alpha * alpha * (Float64(n) + f[unsafe_offset=2])  # N + l
        if not (alpha > 0.0) or not (reach > 0.0) or not (reach < 1e300) or not (abs(f[unsafe_offset=1]) < 1e300):
            raise Error("ValueError: " + String(_WHERE) + ": alpha must be above 0, kappa above minus the number of uncertain inputs, and beta a number")
        var centre = 1.0 - Float64(n) / reach
        var other = 0.5 / reach
        numbers[PN_REACH] = dw(sqrt(reach))
        numbers[PN_MEAN_0] = dw(centre)
        numbers[PN_MEAN] = dw(other)
        numbers[PN_COV_0] = dw(centre + (1.0 - alpha * alpha + f[unsafe_offset=1]))
        numbers[PN_COV] = dw(other)
    return numbers^


def _answer(mut there: LentAnswers, mut fields: List[ResultArray], name: String, shape: List[Int]) raises -> Int:
    """One answer's float64 words: on the device where the call was lent an array, else a field of the RESULT."""
    if there.there:
        return there.make(name.copy(), MEMBER_F64, shape, f5_count(shape) * 8, 0)
    fields.append(f5_field(name.copy(), MEMBER_F64, shape, False))
    return f5_addr(fields[len(fields) - 1])


def propagate_answer(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """propagate(f, mean, cov, args, method, size, seed, alpha, beta, kappa)."""
    var where = String(_WHERE)
    if a[unsafe_offset=_A_MEAN] == 0 or a[unsafe_offset=_A_COV] == 0:
        raise Error("TypeError: " + where + ": mean and cov are required")
    if q[unsafe_offset=I_F] == 0:
        raise Error("TypeError: " + where + ": give f, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
    var method = q[unsafe_offset=_I_METHOD]
    var linear = method == PM_LINEAR
    var wide = ProgramLiterals()
    var plan = points_plan(q[unsafe_offset=I_F], where, "f must be a mojolearn.optimize.UserObjective", wide, 1, linear)
    var d = um_plan_header(plan, UH_D)
    var m = um_plan_header(plan, UH_OUTN)
    var mean_shape = dq_shape(q, _A_MEAN)
    var cov_shape = dq_shape(q, _A_COV)
    var mean = dq_array(a, q, _A_MEAN)
    var cov = dq_array(a, q, _A_COV)
    var args = dq_array(a, q, _A_ARGS)
    var n = mean.words
    if len(mean_shape) > 1 or n < 1:
        raise Error("ValueError: " + where + ": mean is a vector, one number an uncertain input, got the shape " + f5_shape_text(mean_shape))
    if cov.words != n * n or (len(cov_shape) != 2 and n > 1) or (len(cov_shape) == 2 and cov_shape[0] != n):
        raise Error("ValueError: " + where + ": cov has the shape (" + String(n) + ", " + String(n) + "), one row an uncertain input, got "
                    + f5_shape_text(cov_shape))
    if d != n + args.words:
        raise Error("ValueError: " + where + ": the program of f takes " + String(d) + " numbers; mean holds " + String(n) + " and args "
                    + String(args.words))
    var size = q[unsafe_offset=_I_SIZE]
    var seed = q[unsafe_offset=_I_SEED]
    if method == PM_MONTE_CARLO and (size < 2 or seed < 0):
        raise Error("ValueError: " + where + ": size must be at least 2 and seed 0 or more")
    var points = 1 if linear else (2 * n + 1 if method == PM_UNSCENTED else size)
    if points > _MOST // max(n, m) or m > 46340 or n > 46340:
        raise Error("ValueError: " + where + ": the points or the covariance hold more than 2147483647 numbers")
    var p = List[Int32](length=PG_LEN, fill=Int32(0))
    p[PG_METHOD] = Int32(method)
    p[PG_N] = Int32(n)
    p[PG_D] = Int32(d)
    p[PG_M] = Int32(m)
    p[PG_P] = Int32(points)
    p[PG_SLOTS] = Int32(um_plan_header(plan, UH_SLOTS))
    p[PG_PLAN] = Int32(PN_HEAD)
    var numbers = _weights(method, n, size, seed, f)
    numbers.extend(um_widen_plan(plan, wide))
    var call = PgCall(p^, numbers^, mean, cov, args, program_work(plan) + d, where)
    if points_is_asked(plan):
        call.asked.append(points_place(plan))
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.to_mean = _answer(there, fields, String("mean"), [m])
    call.to_cov = _answer(there, fields, String("cov"), [m, m])
    if linear:
        call.to_jac = _answer(there, fields, String("jac"), [m, n])
    else:
        call.to_deviates = _answer(there, fields, String("deviates"), [points, n])
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        pg_run_host(call)
    else:
        pg_run_device(call)
    there.give_into(fields)
    f5_mint(fields^, result)
