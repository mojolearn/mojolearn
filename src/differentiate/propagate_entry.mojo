# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF propagate ADMITS, in the request of differentiate/differentiate_entry.mojo (its operation 6):

  addresses  0 mean, 1 args, 2 cov (float64; a session's float32 tensor on the device)
  ints       those arrays' ranks, extents and dtypes as there; 56 f's handle; 57 the method (propagate_body.mojo PM_*); 58 size; 59 seed; 60 order;
             61 the grid of 'pce' (0 'tensor', 1 'smolyak')
  floats     0 alpha, 1 beta, 2 kappa

One launch a stage (differentiate/propagate_run.mojo); no number of a lent array is read here. Python-free; no state; once per call."""
from autograd.program_literals import ProgramLiterals
from core.d64_words import D64_ONE, D64_ZERO, ddiv, dfrom_int, dmul, dsqrt, dsub, dw
from core.device_lent import LentAnswers
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.special_orth_d64 import sx_nodes_hermite
from differentiate.admit import I_F, dq_array, dq_shape
from differentiate.propagate_body import (
    PG_D, PG_LEN, PG_M, PG_METHOD, PG_N, PG_NODES, PG_P, PG_PLAN, PG_SLOTS, PG_TABLE, PG_TERMS, PM_LINEAR, PM_MONTE_CARLO, PM_PCE, PM_UNSCENTED,
    PN_COV, PN_COV_0, PN_HEAD, PN_MEAN, PN_MEAN_0, PN_REACH, PN_SEED,
)
from differentiate.propagate_run import PgCall, pg_run_device, pg_run_host
from optimize.points_asked_plan import points_is_asked, points_place, points_plan
from optimize.program_work import program_work
from pce.degrees import truncated_degrees
from differentiate.propagate_grid import pg_sparse_grid
from pce.smolyak import Grid
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

comptime _A_MEAN = 0
comptime _A_ARGS = 1
comptime _A_COV = 2
comptime _I_METHOD = 57
comptime _I_SIZE = 58
comptime _I_SEED = 59
comptime _I_ORDER = 60
#: the grid of 'pce': 0 'tensor', Gauss' rule an input, every node beside every other; 1 'smolyak', the sparse one (lane w1419)
comptime _I_GRID = 61
comptime _GRID_SMOLYAK = 1
comptime _MOST = 2147483647
#: the highest order of 'pce', and the most polynomials of its expansion
comptime _MOST_ORDER = 100
comptime _MOST_TERMS = 65536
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
        numbers[PN_REACH] = dsqrt(dw(reach))
        numbers[PN_MEAN_0] = dw(centre)
        numbers[PN_MEAN] = dw(other)
        numbers[PN_COV_0] = dw(centre + (1.0 - alpha * alpha + f[unsafe_offset=1]))
        numbers[PN_COV] = dw(other)
    return numbers^


def _grid(n: Int, order: Int) raises -> Int:
    """The points of 'pce': Gauss' rule of order + 1 nodes a variable."""
    if order < 1 or order > _MOST_ORDER:
        raise Error("ValueError: " + String(_WHERE) + ": order must be between 1 and " + String(_MOST_ORDER))
    var points = 1
    for _ in range(n):  # small-loop(the uncertain inputs)
        if points > _MOST // (order + 1):
            raise Error("ValueError: " + String(_WHERE) + ": 'pce' of " + String(n) + " uncertain inputs at order " + String(order)
                        + " evaluates more than 2147483647 points: lower order, or take 'unscented' or 'monte_carlo'")
        points *= order + 1
    return points


def _expansion(n: Int, order: Int, points: Int, mut p: List[Int32], mut numbers: List[UInt64]) raises:
    """The words of 'pce' (propagate_body.mojo PG_NODES, PG_TERMS, PG_TABLE and the degrees): Gauss' rule for a standard normal variable and the
    orthonormal Hermite polynomials at its nodes, psi_(k + 1) = (x psi_k - sqrt(k) psi_(k - 1)) / sqrt(k + 1)."""
    var q = order + 1
    var degrees = truncated_degrees(List[Int](length=n, fill=order), 1.0, List[Int](length=n, fill=q), _MOST_TERMS)
    var terms = len(degrees) // n
    if terms == 0 or terms > _MOST // points:
        raise Error("ValueError: " + String(_WHERE) + ": the expansion of " + String(n) + " uncertain inputs at order " + String(order)
                    + " has too many terms: lower order")
    p[PG_NODES] = Int32(q)
    p[PG_TERMS] = Int32(terms)
    p[PG_TABLE] = Int32(len(numbers))
    for k in range(len(degrees)):  # small-loop(the structure of the expansion)
        p.append(Int32(degrees[k]))
    var weights = List[UInt64](capacity=q)
    for i in range(q):  # small-loop(the nodes of one rule)
        var node = sx_nodes_hermite(q, i, D64_ONE, D64_ONE)
        numbers.append(node[0])
        weights.append(node[1])
    var at = len(numbers)
    numbers.extend(List[UInt64](length=q * q, fill=D64_ZERO))
    for i in range(q):  # small-loop(as above)
        var x = numbers[at - q + i]
        var before = D64_ZERO
        var here = D64_ONE
        for k in range(q):  # small-loop(the degrees)
            numbers[at + k * q + i] = dmul(weights[i], here)
            var next = ddiv(dsub(dmul(x, here), dmul(dsqrt(dfrom_int(k)), before)), dsqrt(dfrom_int(k + 1)))
            before = here
            here = next


def _sparse(n: Int, order: Int) raises -> Grid:
    """The points of 'pce' with grid='smolyak' (lane w1419; differentiate/propagate_grid.mojo)."""
    if order < 1 or order > _MOST_ORDER:
        raise Error("ValueError: " + String(_WHERE) + ": order must be between 1 and " + String(_MOST_ORDER))
    return pg_sparse_grid(n, order, String(_WHERE))


def _expansion_listed(n: Int, order: Int, grid: Grid, mut p: List[Int32], mut numbers: List[UInt64]) raises:
    """The words of 'pce' over listed points (propagate_body.mojo PG_NODES 0, PG_TERMS, PG_TABLE and the degrees): the terms `_expansion` takes, the
    points' weights and their numbers, variable after variable."""
    var points = len(grid.w)
    var degrees = truncated_degrees(List[Int](length=n, fill=order), 1.0, List[Int](length=n, fill=order + 1), _MOST_TERMS)
    var terms = len(degrees) // n
    if terms == 0 or terms > _MOST // points:
        raise Error("ValueError: " + String(_WHERE) + ": the expansion of " + String(n) + " uncertain inputs at order " + String(order)
                    + " has too many terms: lower order")
    p[PG_NODES] = Int32(0)
    p[PG_TERMS] = Int32(terms)
    p[PG_TABLE] = Int32(len(numbers))
    for k in range(len(degrees)):  # small-loop(the structure of the expansion)
        p.append(Int32(degrees[k]))
    numbers.extend(grid.w.copy())
    numbers.extend(grid.x.copy())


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
    var order = q[unsafe_offset=_I_ORDER]
    var points = 1 if linear else (2 * n + 1 if method == PM_UNSCENTED else size)
    var listed = method == PM_PCE and q[unsafe_offset=_I_GRID] == _GRID_SMOLYAK
    var grid = Grid(List[UInt64](), List[UInt64]())
    if listed:
        grid = _sparse(n, order)
        points = len(grid.w)
    elif method == PM_PCE:
        points = _grid(n, order)
    if points > _MOST // max(n, m) or m > 46340 or n > 46340:
        raise Error("ValueError: " + where + ": the points or the covariance hold more than 2147483647 numbers")
    var p = List[Int32](length=PG_LEN, fill=Int32(0))
    p[PG_METHOD] = Int32(method)
    p[PG_N] = Int32(n)
    p[PG_D] = Int32(d)
    p[PG_M] = Int32(m)
    p[PG_P] = Int32(points)
    p[PG_SLOTS] = Int32(um_plan_header(plan, UH_SLOTS))
    var numbers = _weights(method, n, size, seed, f)
    if listed:
        _expansion_listed(n, order, grid, p, numbers)
    elif method == PM_PCE:
        _expansion(n, order, points, p, numbers)
    p[PG_PLAN] = Int32(len(numbers))
    var terms = Int(p[PG_TERMS])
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
        if terms > 0:
            call.to_coef = _answer(there, fields, String("coef"), [terms, m])
            call.to_weights = _answer(there, fields, String("weights"), [terms, points])
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        pg_run_host(call)
    else:
        pg_run_device(call)
    there.give_into(fields)
    f5_mint(fields^, result)
