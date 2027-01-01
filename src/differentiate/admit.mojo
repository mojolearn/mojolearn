# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A CALL OF THE NUMERICAL DERIVATIVES ADMITS: the request of differentiate/differentiate_entry.mojo read, checked in SciPy's words, and laid out
as the words every column's bodies read (differentiate/words.mojo).

THE PROGRAM is a UserObjective's, lowered once (optimize/fn_shared.mojo) and widened to 64-bit words. Its inputs hold x's numbers, then args', in
order. What x is depends on the function:

  derivative                       one number; the program answers one
  derivative(preserve_shape=True)  one number, and the program answers several values at it, each an element of the answer (as
                                   integrate.tanhsinh takes one); or, where the program's first input holds as many values as x, all of x, and it
                                   answers as many: element k of its answer is f at x[k]
  jacobian, hessian                x[:, b], the variables at point b

A PROGRAM THAT CALLS FUNCTIONS OF THE LIBRARY is admitted by the same words (optimize/points_asked_plan.mojo) and run by
differentiate/ladder_asked.mojo; its second derivatives, which difference_vjp forms, are differences of two pulls (differentiate/exact_body.mojo), and
the third ones of of='hessian' are refused. Its values are float32 numbers under the float64 stencil: rtol is SciPy's default for float32 where none is given, and one between 0 and 2^-20 is refused.

Python-free; no state; each function once per call."""
from core.d64_words import dw
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_rank_shape, f5_shape_text
from core.lent_operand import LENT_RECAST
from core.lent_options import lent_options
from core.member_dtypes import MEMBER_F32
from differentiate.call import JOB_CHECK, JOB_PULL, DqArray, DqCall
from differentiate.exact_body import DQ_PULL_ASKS
from differentiate.stencil import dq_tables
from differentiate.words import (
    DK_ELEMENTS, DK_HESSIAN, DK_JACOBIAN, DK_WHOLE, DQ_ARGS, DQ_ARG_STEP, DQ_AXES, DQ_COUNT, DQ_D, DQ_GIVES_X, DQ_HALF, DQ_KIND, DQ_LEN, DQ_M,
    DQ_MAXITER, DQ_MOST_AXES, DQ_MOVED, DQ_OUT, DQ_PAIRS, DQ_PLAN, DQ_POINTS, DQ_ROWS, DQ_SHAPE, DQ_SLOTS, DQ_UNITS, DQ_X_WORDS,
    PR_AGREE_ATOL, PR_AGREE_RTOL, PR_ATOL, PR_HEAD, PR_INNER, PR_RTOL, ROW_ARGS, ROW_PICK, ROW_SIDE, ROW_STEP, ROW_X, dq_layout,
)
from autograd.program_literals import ProgramLiterals
from optimize.points_asked_cells import PA_LEAST_TOL
from optimize.points_asked_plan import PointsPlace, points_is_asked, points_place, points_plan, points_weighed
from optimize.program_work import program_work
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, uh_in_size

# ---- the request (differentiate/differentiate_entry.mojo THE REQUEST)
comptime A_X = 0
comptime A_ARGS = 1
comptime A_STEP = 2
comptime A_SIDE = 3
comptime A_GIVEN = 4
comptime A_TOL = 5
comptime A_TOL_KEYS = 6
comptime I_DTYPE = 48
comptime I_F = 56
comptime I_MAXITER = 57
comptime I_ORDER = 58
comptime I_PRESERVE = 59
comptime I_OF = 60
comptime I_TOL = 61
comptime I_TOL_KEYS = 62
comptime I_MODE = 63  # check_gradient's mode: 0 'reverse', 1 'forward' (lane w1401)
comptime F_FACTOR = 0
comptime F_ATOL = 1
comptime F_RTOL = 2

comptime _MOST = 2147483647
comptime _MOST_ITERATIONS = 1048576
comptime _MOST_ORDER = 512
comptime _LARGEST = Float64(1.7976931348623157e308)
#: SciPy's defaults for float64: its smallest normal number, and the square root of its epsilon
comptime _ATOL = Float64(2.2250738585072014e-308)
comptime _RTOL = Float64(1.4901161193847656e-08)
#: SciPy's for float32, the square root of its epsilon: of a program whose values are float32 numbers
comptime _RTOL_SINGLE = Float64(3.4526698300124393e-04)
#: a Hessian's rtol is at least 100 epsilons
comptime _LEAST_RTOL = Float64(2.220446049250313e-14)
comptime _NOT_SCALARS = "ValueError: Tolerances and step parameters must be non-negative scalars."


def dq_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Array k's shape as the caller gave it."""
    return f5_rank_shape(q, k, 8 + 8 * k)


def dq_array(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> DqArray:
    """Array k where it lies; no numbers where it was not given."""
    if a[unsafe_offset=k] == 0:
        return DqArray(0, 0, 0)
    var dtype = q[unsafe_offset=I_DTYPE + k]
    var lent = 1 if on_device(dtype) else 0
    if lent != 0 and k != A_GIVEN and (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
        lent |= 1 << LENT_RECAST
    return DqArray(a[unsafe_offset=k], f5_count(dq_shape(q, k)), lent)


def _wider(mut shape: List[Int], own: List[Int], where: String) raises:
    """`shape` broadcast with another array's."""
    while len(shape) < len(own):  # small-loop(the axes)
        shape.insert(0, 1)
    for i in range(len(own)):  # small-loop(the axes, the last first)
        var here = len(shape) - 1 - i
        var extent = own[len(own) - 1 - i]
        if extent != 1 and shape[here] != 1 and extent != shape[here]:
            raise Error("ValueError: " + where + ": the shapes of x, args, initial_step, step_direction and the program's values do not "
                        + "broadcast together")
        if shape[here] == 1:
            shape[here] = extent


def _row(mut p: List[Int], row: Int, own: List[Int], shape: List[Int], name: String, where: String) raises:
    """The strides of an array of shape `own` along the grid `shape`."""
    if len(own) > len(shape):
        raise Error("ValueError: " + where + ": " + name + " of shape " + f5_shape_text(own) + " does not broadcast to x's, " + f5_shape_text(shape))
    var step = 1
    for i in range(len(own)):  # small-loop(the axes, the last first)
        var here = len(shape) - 1 - i
        var extent = own[len(own) - 1 - i]
        if extent == 1:
            continue
        if extent != shape[here]:
            raise Error("ValueError: " + where + ": " + name + " of shape " + f5_shape_text(own) + " does not broadcast to x's, "
                        + f5_shape_text(shape))
        p[DQ_ROWS + row * DQ_MOST_AXES + here] = step
        step *= extent


def _values_shape(plan: List[Float32]) -> List[Int]:
    """The shape of the program's answer: none for one value, a vector's, or a matrix's."""
    var shape = List[Int]()
    var rows = um_plan_header(plan, UH_OUT_ROWS)
    var cols = um_plan_header(plan, UH_OUT_COLS)
    if rows > 1 and cols > 1:
        shape.append(rows)
        shape.append(cols)
    elif rows * cols > 1:
        shape.append(rows * cols)
    return shape^


struct DqSettings(Movable):
    """The numbers of the iteration."""

    var half: Int
    var maxiter: Int
    var factor: Float64
    var atol: Float64
    var rtol: Float64
    var given: Bool   # tolerances were
    var rtol_given: Bool

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.factor = f[unsafe_offset=F_FACTOR]
        self.atol = _ATOL
        self.rtol = _RTOL
        var options = lent_options(a[unsafe_offset=A_TOL], a[unsafe_offset=A_TOL_KEYS], q[unsafe_offset=I_TOL], q[unsafe_offset=I_TOL_KEYS])
        self.given = options.given and len(options.keys) > 0
        var seen = 0
        var k = options.find("atol", seen)
        if k >= 0:
            self.atol = options.values[k]
        k = options.find("rtol", seen)
        self.rtol_given = k >= 0
        if k >= 0:
            self.rtol = options.values[k]
        if seen != len(options.keys):
            raise Error("ValueError: " + where + ": tolerances takes atol and rtol, got " + options.keys_text())
        if not (self.atol >= 0.0) or not (self.rtol >= 0.0) or not (self.factor >= 0.0):
            raise Error(_NOT_SCALARS)
        if self.factor == 0.0 or self.factor == 1.0 or self.factor > _LARGEST:
            raise Error("ValueError: " + where + ": step_factor must be above 0, finite and other than 1: the points of a stencil would be one point")
        self.maxiter = q[unsafe_offset=I_MAXITER]
        if self.maxiter < 1:
            raise Error("ValueError: `maxiter` must be a positive integer.")
        var order = q[unsafe_offset=I_ORDER]
        if order < 1:
            raise Error("ValueError: `order` must be a positive integer.")
        if self.maxiter > _MOST_ITERATIONS or order > _MOST_ORDER:
            raise Error("ValueError: " + where + ": maxiter must be at most 1048576 and order at most 512")
        self.half = (order + 1) // 2


def dq_admit(asked: Int, job: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, settings: DqSettings, where: String,
             mut answer: List[Int]) raises -> DqCall:
    """The call of derivative (`asked` DK_ELEMENTS), jacobian or hessian, for its answer, its check or its gradient. `answer`: the shape of the
    derivatives."""
    if a[unsafe_offset=A_X] == 0:
        raise Error("TypeError: " + where + ": x is required")
    if q[unsafe_offset=I_F] == 0:
        raise Error("TypeError: " + where + ": give f, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of x")
    var wide = ProgramLiterals()
    var plan = points_plan(q[unsafe_offset=I_F], where, "f must be a mojolearn.optimize.UserObjective", wide, 1, job == JOB_CHECK)
    var d = um_plan_header(plan, UH_D)
    var values = um_plan_header(plan, UH_OUTN)
    var asked_places = List[PointsPlace]()
    var rtol = settings.rtol
    if points_is_asked(plan):
        if job == JOB_PULL and asked == DK_HESSIAN:
            raise Error("ValueError: " + where + ": the program of f calls functions of the library, and the gradient of a Hessian is f's third "
                        + "derivative: such a function gives its derivative once (its pull), in float32, and a third derivative would "
                        + "be a difference of differences of it, which keeps no digits to answer with. of='derivative' and of='jacobian' take "
                        + "such a program")
        if job != JOB_PULL:
            asked_places.append(points_place(plan))
        # f's values are float32 numbers, whatever x's are: SciPy's defaults for float32 stand, and a tolerance they cannot show
        # is refused (optimize/points_asked_cells.mojo PA_LEAST_TOL). A tolerance of 0 asks for every iteration
        if not settings.rtol_given:
            rtol = _RTOL_SINGLE
        elif rtol > 0.0 and rtol < PA_LEAST_TOL:
            raise Error("ValueError: " + where + ": the program of f calls functions of the library, whose answers are float32 numbers: "
                        + "tolerances' rtol must be 0 or at least 2**-20 (9.5e-07), got " + String(rtol))
    var x_shape = dq_shape(q, A_X)
    var x = dq_array(a, q, A_X)
    var args = dq_array(a, q, A_ARGS)
    var step = dq_array(a, q, A_STEP)
    var side = dq_array(a, q, A_SIDE)
    if x.words < 1:
        raise Error("ValueError: " + where + ": x is empty")
    var step_shape = dq_shape(q, A_STEP) if step.words > 0 else List[Int]()
    var side_shape = dq_shape(q, A_SIDE) if side.words > 0 else List[Int]()
    var p = List[Int](length=DQ_LEN, fill=0)
    p[DQ_D] = d
    p[DQ_SLOTS] = um_plan_header(plan, UH_SLOTS)
    p[DQ_HALF] = settings.half
    p[DQ_MAXITER] = settings.maxiter
    p[DQ_X_WORDS] = x.words
    p[DQ_ARGS] = args.words
    p[DQ_MOVED] = 1
    p[DQ_M] = 1
    p[DQ_OUT] = 1
    p[DQ_PAIRS] = 1
    var grid = x_shape.copy()   # what a row of strides runs along
    if asked == DK_ELEMENTS:
        var preserve = q[unsafe_offset=I_PRESERVE] != 0
        var first = um_plan_header(plan, uh_in_size(0))
        p[DQ_GIVES_X] = 0 if job == JOB_PULL else 1
        if preserve and first > 1:
            if first != x.words or values != x.words:
                raise Error("ValueError: " + where + ": with preserve_shape=True the program of f takes one x, or all " + String(x.words) + " of them and "
                            + "answers as many values; its first input holds " + String(first) + " and it answers " + String(values))
            if d - first != args.words:
                raise Error("ValueError: " + where + ": args holds " + String(args.words) + " numbers; the program of f takes " + String(d - first)
                            + " after x")
            p[DQ_KIND] = DK_WHOLE
            p[DQ_M] = first
            p[DQ_MOVED] = first
            p[DQ_OUT] = first
            p[DQ_POINTS] = 1
            p[DQ_UNITS] = 1
            answer = x_shape.copy()
        else:
            if first != 1:
                raise Error("ValueError: " + where + ": the program of f takes one x at a time, one value, and its first input holds " + String(first)
                            + ": jacobian and hessian take a program of several variables")
            if not preserve and values != 1:
                raise Error("ValueError: " + where + ": the program of f answers " + String(values) + " values at one x, and derivative takes one: give "
                            + "preserve_shape=True")
            var stacked = List[Int]()  # one array of args
            var many = 0
            if args.words > 0:
                var own = dq_shape(q, A_ARGS)
                many = own[0] if len(own) > 0 else 1
                for k in range(1, len(own)):  # small-loop(the axes)
                    stacked.append(own[k])
            if d != 1 + many:
                raise Error("ValueError: " + where + ": the program of f takes " + String(d) + " numbers; x and the " + String(many)
                            + " arrays of args are " + String(1 + many))
            var picked = _values_shape(plan) if preserve else List[Int]()
            _wider(grid, stacked, where)
            _wider(grid, step_shape, where)
            _wider(grid, side_shape, where)
            var same = f5_count(grid) == 1  # (every array holds one number)
            _wider(grid, picked, where)
            answer = grid.copy()
            if same and values > 1 and job != JOB_PULL:
                # every value is asked for at the one x: one unit follows them all, where a unit each would evaluate them all each time
                p[DQ_KIND] = DK_JACOBIAN
                p[DQ_OUT] = values
                p[DQ_POINTS] = 1
                p[DQ_UNITS] = 1
                grid = [1]
            else:
                p[DQ_KIND] = DK_ELEMENTS
                p[DQ_ARG_STEP] = f5_count(stacked)
                if len(grid) > DQ_MOST_AXES:
                    raise Error("ValueError: " + where + ": the answer has more than 8 axes")
                _row(p, ROW_X, x_shape, grid, "x", where)
                _row(p, ROW_ARGS, stacked, grid, "args", where)
                _row(p, ROW_PICK, picked, grid, "the program's answer", where)
                p[DQ_POINTS] = f5_count(grid)
                p[DQ_UNITS] = p[DQ_POINTS]
    else:
        if len(x_shape) < 1:
            raise Error("ValueError: Argument `x` must be at least 1-D.")
        var m = x_shape[0]
        if d != m + args.words:
            raise Error("ValueError: " + where + ": the program of f takes " + String(d) + " numbers; the first axis of x, whose shape is "
                        + f5_shape_text(x_shape) + ", holds " + String(m) + " and args " + String(args.words))
        p[DQ_KIND] = asked
        p[DQ_M] = m
        p[DQ_POINTS] = x.words // m
        p[DQ_PAIRS] = m
        answer.clear()
        if asked == DK_HESSIAN:
            if values != 1:
                raise Error("ValueError: " + where + ": the program of f answers " + String(values) + " values; a Hessian is of one")
            p[DQ_PAIRS] = m * (m + 1) // 2
            answer.append(m)
        else:
            p[DQ_OUT] = values
            answer = _values_shape(plan)
        p[DQ_UNITS] = p[DQ_PAIRS] * p[DQ_POINTS]
        for k in range(len(x_shape)):  # small-loop(the axes)
            answer.append(x_shape[k])
    var last = len(grid)
    if last > DQ_MOST_AXES or len(answer) > DQ_MOST_AXES:
        raise Error("ValueError: " + where + ": the answer has more than 8 axes")
    p[DQ_AXES] = last
    for k in range(last):  # small-loop(the axes)
        p[DQ_SHAPE + k] = grid[k]
    _row(p, ROW_STEP, step_shape.copy() if f5_count(step_shape) > 1 else List[Int](), grid, "initial_step", where)
    _row(p, ROW_SIDE, side_shape.copy() if f5_count(side_shape) > 1 else List[Int](), grid, "step_direction", where)
    p[DQ_COUNT] = f5_count(answer)
    if job == JOB_PULL and points_is_asked(plan):
        # lane w1265: a unit asks the program's pull by the gradient given, at two points (differentiate/exact_body.mojo `dq_pull_ask`)
        plan = points_weighed(plan, DQ_PULL_ASKS)
        asked_places.append(points_place(plan))
        p[DQ_SLOTS] = um_plan_header(plan, UH_SLOTS)
    dq_layout(p, job == JOB_PULL and asked == DK_HESSIAN)
    if p[DQ_COUNT] > _MOST or p[DQ_D] * p[DQ_PAIRS] * p[DQ_POINTS] > _MOST or p[DQ_X_WORDS] > _MOST or p[DQ_ARGS] > _MOST:
        raise Error("ValueError: " + where + ": the answer or its gradient holds more than 2147483647 numbers")
    # the numbers
    var numbers = List[UInt64](length=PR_HEAD, fill=UInt64(0))
    numbers[PR_ATOL] = dw(settings.atol)
    numbers[PR_RTOL] = dw(rtol)
    numbers[PR_INNER] = dw(max(rtol, _LEAST_RTOL if rtol > 0.0 else Float64(0)) / 100.0)
    numbers[PR_AGREE_ATOL] = dw(f[unsafe_offset=F_ATOL])
    numbers[PR_AGREE_RTOL] = dw(f[unsafe_offset=F_RTOL])
    dq_tables(settings.half, settings.maxiter, settings.factor, p, numbers)
    p[DQ_PLAN] = len(numbers)
    numbers.extend(um_widen_plan(plan, wide))
    var expected = 1 + 2 * settings.half + 2 * min(settings.maxiter - 1, 3)
    if asked == DK_HESSIAN:
        expected *= expected
    var work = program_work(plan) + 8 * p[DQ_OUT]
    var call = DqCall(job, p^, numbers^, plan^, x, args, step, side, work, expected)
    call.asked = asked_places^
    call.where = where.copy()
    call.forward = job == JOB_CHECK and q[unsafe_offset=I_MODE] != 0
    call.given = dq_array(a, q, A_GIVEN)
    call.there = x.lent != 0 or args.lent != 0 or step.lent != 0 or side.lent != 0 or call.given.lent != 0
    return call^


def dq_low_rtol(rtol: Float64) -> Bool:
    """Whether a Hessian's rtol is one SciPy raises."""
    return rtol > 0.0 and rtol < _LEAST_RTOL
