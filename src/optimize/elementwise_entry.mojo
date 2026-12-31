# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize.elementwise behind the C interface (lane w1235): the table "mojolearn.optimize.elementwise.v1"
(core/schema/functions/optimize_elementwise.json).

  1 find_root            a root in each bracket, by Chandrupatla's method
  2 find_minimum         a minimum in each three-point bracket, by Chandrupatla's method
  3 bracket_root         a bracket of a root, grown from two points
  4 bracket_minimum      a bracket of a minimum, grown from three
  5 find_root_vjp        the gradient, in args, of a number whose gradient in find_root's x is given
  6 find_minimum_vjp     the same of find_minimum's x and f_x

f is a UserObjective over a saved mojolearn.ops program of x and one number of each array of args; it answers one value. No
Python function is called. A program that calls functions of the library is replayed by a session at the points the elements ask,
one evaluation an element a round (optimize/points_asked_run.mojo); decided once, by `_Program`. Its values and derivatives are float32
numbers: a float64 call searches with float32's xrtol, and says so (`_tolerances`).
The arrays broadcast, and each element of the broadcast is a problem of its own.

THE WORD OF A CALL. float32 where every array given is float32, else float64: a float32 array beside a float64 one is widened.
A float64 call reads the program's numbers as they were written (autograd/program_literals.mojo).

THE REQUEST (EW_FN_ADDRESSES, _INTS, _FLOATS): array k's address at k, its rank at int 10 k, its extents behind it, its dtype
at 10 k + 9:
  1 .. 6   the solver's own arrays, in the order of elementwise_words.mojo (a bracket search)
  10 x, 11 grad_x, 12 grad_f_x (a gradient)
  addresses 0 init and 7 args, array lists (core/fn_array_list.mojo); 8, 9 the tolerances' numbers and keys
  ints      130 f's handle, 131 maxiter, 132 whether it is given, 133 the tolerances given, 134 the bytes of their keys

ON THE DEVICE every element runs there (optimize/elementwise_device.mojo); of a call that was lent an array every answer stays
there. No state; each function of this file once per call."""
from core.device_lent import LentAnswers, on_device_array
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import FnArray, FnIntPtr, fn_array
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_ints, f5_mint, f5_shape_text
from core.d64_words import dw
from core.lent_options import LentOptions, lent_options
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8, member_dtype_bytes
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.width_words import uflush
from autograd.program_literals import ProgramLiterals
from optimize.elementwise_body import EW_CURVE_ASKS
from optimize.elementwise_call import ElementCall, ElementSource
from optimize.elementwise_device import ew_pull_device, ew_search_device
from optimize.elementwise_host import ew_pull_host, ew_search_host
from optimize.elementwise_words import (
    BI_XL0, EG_AXES, EW_BRACKET_MINIMUM, EW_BRACKET_ROOT, EW_MINIMUM, EW_ROOT, ew_finds, ew_own, ew_points,
)
from optimize.points_asked_plan import points_is_asked, points_place, points_plan
from optimize.program_work import program_work
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS, uh_in_size

comptime EW_FN_ABI = "mojolearn.optimize.elementwise.v1"
comptime EW_FN_FIND_ROOT = 1
comptime EW_FN_FIND_MINIMUM = 2
comptime EW_FN_BRACKET_ROOT = 3
comptime EW_FN_BRACKET_MINIMUM = 4
comptime EW_FN_ROOT_VJP = 5
comptime EW_FN_MINIMUM_VJP = 6
comptime EW_FN_OPERATION_COUNT = 7  # one past the highest code
comptime EW_FN_OPERATIONS = "1 find_root -;2 find_minimum -;3 bracket_root -;4 bracket_minimum -;5 find_root_vjp -;6 find_minimum_vjp -"
comptime EW_FN_ADDRESSES = 13
comptime EW_FN_INTS = 135
comptime EW_FN_FLOATS = 0

comptime _A_INIT = 0
comptime _A_OWN = 1
comptime _A_ARGS = 7
comptime _A_TOLERANCES = 8
comptime _A_KEYS = 9
comptime _A_X = 10
comptime _A_GRAD = 11
comptime _A_GRAD_VALUE = 12
comptime _I_FUN = 130
comptime _I_MAXITER = 131
comptime _I_MAXITER_GIVEN = 132
comptime _I_TOLERANCES = 133
comptime _I_KEYS = 134

#: The axes of the elements: an answer has one more in front.
comptime _MOST_AXES = EG_AXES - 1
comptime _MOST_ITERATIONS = 2147483646


def _name(operation: Int) -> String:
    var names: List[String] = ["", "find_root", "find_minimum", "bracket_root", "bracket_minimum", "find_root_vjp",
                               "find_minimum_vjp"]
    return names[operation].copy()


@fieldwise_init
struct _Array(Copyable, Movable):
    """An array of the call: what the column reads of it, and its shape."""

    var source: ElementSource
    var dims: List[Int]


def _array(var given: FnArray, word: Int) -> _Array:
    var there = on_device_array(given)
    var count = given.count()
    var source = ElementSource(given.address, count, given.dtype == MEMBER_F64, there, word)
    return _Array(source^, given.dims.copy())


struct _Arrays(Movable):
    """The call's arrays, what they broadcast to, and whether one is float64, or lies on the device."""

    var own: List[_Array]
    var shape: List[Int]
    var wide: Bool
    var there: Bool

    def __init__(out self):
        self.own = List[_Array]()
        self.shape = List[Int]()
        self.wide = False
        self.there = False

    def add(mut self, var one: _Array, where: String) raises:
        """One more array, broadcast with those before it as numpy broadcasts."""
        while len(self.shape) < len(one.dims):  # small-loop(the axes)
            self.shape.insert(0, 1)
        for k in range(len(one.dims)):  # small-loop(the axes, the last first)
            var here = len(self.shape) - 1 - k
            var extent = one.dims[len(one.dims) - 1 - k]
            if extent != 1 and self.shape[here] != 1 and extent != self.shape[here]:
                raise Error("ValueError: " + where + ": the arrays do not broadcast together: one has the shape "
                            + f5_shape_text(one.dims) + ", the others make " + f5_shape_text(self.shape))
            if self.shape[here] == 1:
                self.shape[here] = extent
        if len(self.shape) > _MOST_AXES:
            raise Error("ValueError: " + where + ": the arrays broadcast to " + String(len(self.shape)) + " axes; at most "
                        + String(_MOST_AXES) + " are supported")
        self.wide = self.wide or one.source.wide
        self.there = self.there or one.source.there
        self.own.append(one^)

    def strides(self, k: Int) -> List[Int]:
        """Array k's strides along the axes of `shape`, 0 where it repeats."""
        ref dims = self.own[k].dims
        var strides = List[Int](length=EG_AXES, fill=0)
        var step = 1
        for i in range(len(dims)):  # small-loop(the axes, the last first)
            var extent = dims[len(dims) - 1 - i]
            if extent != 1:
                strides[len(self.shape) - 1 - i] = step
            step *= extent
        return strides^


def _args(a: FnIntPtr, first: Int, mut arrays: _Arrays, where: String) raises -> Int:
    """The arrays of args, whose numbers follow word `first` - 1 of an element's inputs: how many there are."""
    var items = fn_array_list(a[unsafe_offset=_A_ARGS])
    for k in range(len(items)):  # small-loop(the program's inputs after x)
        arrays.add(_array(items[k].copy(), first + k), where)
    return len(items)


def _init(a: FnIntPtr, points: Int, mut arrays: _Arrays, where: String) raises:
    """init: a tuple of the bracket's `points` arrays, or one array of them along its first axis."""
    var items = fn_array_list(a[unsafe_offset=_A_INIT])
    var names = String("(xl, xr)") if points == 2 else String("(xl, xm, xr)")
    if len(items) == points:
        for k in range(points):  # small-loop(two points, or three)
            arrays.add(_array(items[k].copy(), k), where)
        return
    if len(items) != 1 or items[0].rank() < 1 or items[0].dims[0] != points:
        raise Error("ValueError: " + where + ": init must be the " + String(points) + " arrays " + names
                    + " of a bracket, or one array with them along its first axis")
    var whole = _array(items[0].copy(), 0)
    var dims = List[Int](capacity=len(whole.dims))
    for k in range(1, len(whole.dims)):  # small-loop(the axes)
        dims.append(whole.dims[k])
    var count = whole.source.count // points
    var bytes = 8 if whole.source.wide else 4
    for k in range(points):  # small-loop(two points, or three)
        arrays.add(_Array(ElementSource(whole.source.address + k * count * bytes, count, whole.source.wide, whole.source.there, k),
                          dims.copy()), where)


struct _Program(Movable):
    var plan: List[Float32]
    var literals: ProgramLiterals

    def __init__(out self, handle: Int, args: Int, where: String, evaluations: Int = 1) raises:
        """f's program: x, then a number of each array of args; one value. `evaluations`: the most an element of a launch asks of a
        program that calls functions of the library."""
        if handle == 0:
            raise Error("TypeError: " + where + ": give f, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
        var literals = ProgramLiterals()
        var plan = points_plan(handle, where, "f must be a mojolearn.optimize.UserObjective", literals, evaluations)
        if um_plan_header(plan, uh_in_size(0)) != 1:
            raise Error("ValueError: " + where + ": the first input of the program of f holds "
                        + String(um_plan_header(plan, uh_in_size(0))) + " values; it is x, one number: every element is an "
                        + "evaluation of its own")
        if um_plan_header(plan, UH_D) != 1 + args:
            raise Error("ValueError: " + where + ": the program of f takes " + String(um_plan_header(plan, UH_D))
                        + " numbers; x and one of each array of args are " + String(1 + args))
        if um_plan_header(plan, UH_OUTN) != 1:
            raise Error("ValueError: " + where + ": the program of f answers " + String(um_plan_header(plan, UH_OUTN))
                        + " values; it must answer one")
        self.plan = plan^
        self.literals = literals^


def _number[W: DType](v: Float64) -> Scalar[W]:
    """A float64 setting as the call's word."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(v))
    else:
        return uflush(rebind[Scalar[W]](Float32(v)))


def _call[W: DType](program: _Program, arrays: _Arrays, args: Int, stride: Int, where: String) raises -> ElementCall[W]:
    """The program in the call's word, and the arrays."""
    var plan = List[Scalar[W]](capacity=len(program.plan))
    comptime if W == DType.uint64:
        var wide = um_widen_plan(program.plan, program.literals)
        for k in range(len(wide)):  # admission: the program's words, once per call
            plan.append(rebind[Scalar[W]](wide[k]))
    else:
        for k in range(len(program.plan)):  # admission: the program's words, once per call
            plan.append(rebind[Scalar[W]](program.plan[k]))
    var call = ElementCall[W](plan^, um_plan_header(program.plan, UH_SLOTS), program_work(program.plan), args, stride, arrays.shape)
    for k in range(len(arrays.own)):  # small-loop(the call's arrays)
        call.source(arrays.own[k].source.copy(), arrays.strides(k))
    call.there = arrays.there and call.elements > 0
    if points_is_asked(program.plan):
        call.asked.append(points_place(program.plan))
        call.where = where.copy()
    return call^


def _tolerances[W: DType](kind: Int, options: LentOptions, where: String, asked: Bool,
                          mut notices: List[String]) raises -> List[Scalar[W]]:
    """xatol, xrtol, fatol, frtol in the call's word: scipy's defaults for its precision, each one given in their place. `asked`: f is
    replayed, so its numbers are float32 whatever the call's word, and xrtol is no smaller than float32's default; said to the caller."""
    var wide = W == DType.uint64
    var tiny = Float64(2.2250738585072014e-308) if wide else Float64(1.1754943508222875e-38)
    var eps = Float64(2.220446049250313e-16) if wide else Float64(1.1920928955078125e-07)
    var root_eps = Float64(1.4901161193847656e-08) if wide else Float64(0.00034526698300124393)
    var values: List[Float64] = [4.0 * tiny, 4.0 * eps, tiny, 0.0]
    if kind == EW_MINIMUM:
        values = [tiny, root_eps, tiny, tiny]
    var names: List[String] = ["xatol", "xrtol", "fatol", "frtol"]
    var seen = 0
    for k in range(4):  # small-loop(the four tolerances)
        var at = options.find(names[k], seen)
        if at < 0:
            continue
        if not (options.values[at] >= 0.0):
            raise Error("ValueError: Tolerances must be non-negative scalars.")
        values[k] = options.values[at]
    if seen != len(options.keys):
        raise Error("TypeError: " + where + ": tolerances takes xatol, xrtol, fatol and frtol, got " + options.keys_text())
    if asked and wide and ew_finds(kind):
        var least = Float64(0.00034526698300124393) if kind == EW_MINIMUM else Float64(4.76837158203125e-07)
        if values[1] < least:
            values[1] = least
            notices.append("the program calls functions of the library, whose answers are float32 numbers: `xrtol` is raised to "
                           + String(least) + ", the least they can show")
    var words = List[Scalar[W]](capacity=4)
    for k in range(4):  # small-loop(the four tolerances)
        words.append(_number[W](values[k]))
    return words^


def _place(mut fields: List[ResultArray], mut there: LentAnswers, lent: Bool, name: String, dtype: Int,
           shape: List[Int]) raises -> Int:
    """The next answer's address: device words of a call that was lent an array, else a field of the host's."""
    if lent:
        return there.make(name.copy(), dtype, shape, f5_count(shape) * member_dtype_bytes(dtype), len(fields))
    fields.append(f5_field(name, dtype, shape, False))
    return f5_addr(fields[len(fields) - 1])


def _search[W: DType](kind: Int, given: Int, limit: Int, program: _Program, arrays: _Arrays, args: Int, options: LentOptions,
                      where: String, result: Int) raises:
    """The run and the answers, in the order of scipy's result."""
    comptime dtype = MEMBER_F64 if W == DType.uint64 else MEMBER_F32
    var call = _call[W](program, arrays, args, ew_own(kind) + args, where)
    call.kind = kind
    call.given = given
    var notices = List[String]()
    call.settings = _tolerances[W](kind, options, where, len(call.asked) > 0, notices)
    call.limit = limit
    if limit < 0:  # find_root's None: the halvings between the largest number and the smallest normal one
        call.limit = 2046 if W == DType.uint64 else 254
    var shape = arrays.shape.copy()
    var points: List[Int] = [ew_points(kind)]
    points.extend(shape.copy())
    var finds = ew_finds(kind)
    var lent = call.there
    var fields = List[ResultArray]()
    var there = LentAnswers(lent)
    call.success = _place(fields, there, lent, "success", MEMBER_U8, shape)
    call.status = _place(fields, there, lent, "status", MEMBER_I32, shape)
    if finds:
        call.found = _place(fields, there, lent, "x", dtype, shape)
        call.value = _place(fields, there, lent, "f_x", dtype, shape)
        call.nfev = _place(fields, there, lent, "nfev", MEMBER_I32, shape)
        call.nit = _place(fields, there, lent, "nit", MEMBER_I32, shape)
    call.bracket = _place(fields, there, lent, "bracket", dtype, points)
    call.values = _place(fields, there, lent, "f_bracket", dtype, points)
    if not finds:
        call.nfev = _place(fields, there, lent, "nfev", MEMBER_I32, shape)
        call.nit = _place(fields, there, lent, "nit", MEMBER_I32, shape)
    if call.elements > 0:
        var refused: Bool
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            refused = ew_search_host[W](call)
        else:
            refused = ew_search_device[W](call)
        if refused:
            raise Error("ValueError: All elements of `factor` must be greater than 1.")
    there.give_into(fields)
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _searched(kind: Int, a: FnIntPtr, q: FnIntPtr, where: String, result: Int) raises:
    """A search's arguments."""
    var arrays = _Arrays()
    var given = 0
    var own = ew_own(kind)
    if ew_finds(kind):
        _init(a, ew_points(kind), arrays, where)
    else:
        if a[unsafe_offset=_A_OWN + BI_XL0] == 0:
            raise Error("TypeError: " + where + ": " + ("xl0" if kind == EW_BRACKET_ROOT else "xm0") + " is required")
        for k in range(own):  # small-loop(the search's own arrays)
            if a[unsafe_offset=_A_OWN + k] == 0:
                continue
            given |= 1 << k
            arrays.add(_array(fn_array(a, q, _A_OWN + k, 10 * (_A_OWN + k), 10 * (_A_OWN + k) + 9), k), where)
    var args = _args(a, own, arrays, where)
    var program = _Program(q[unsafe_offset=_I_FUN], args, where)
    var limit = -1
    if q[unsafe_offset=_I_MAXITER_GIVEN] != 0:
        limit = q[unsafe_offset=_I_MAXITER]
        if limit < 0:
            raise Error("ValueError: `maxiter` must be a non-negative integer.")
        limit = min(limit, _MOST_ITERATIONS)
    var options = lent_options(a[unsafe_offset=_A_TOLERANCES], a[unsafe_offset=_A_KEYS], q[unsafe_offset=_I_TOLERANCES],
                               q[unsafe_offset=_I_KEYS])
    if arrays.wide:
        _search[DType.uint64](kind, given, limit, program, arrays, args, options, where, result)
    else:
        _search[DType.float32](kind, given, limit, program, arrays, args, options, where, result)


def _pull[W: DType](minimum: Bool, valued: Bool, program: _Program, arrays: _Arrays, args: Int, where: String,
                    result: Int) raises:
    comptime dtype = MEMBER_F64 if W == DType.uint64 else MEMBER_F32
    var call = _call[W](program, arrays, args, 3 + args, where)
    call.minimum = minimum
    call.valued = valued
    var shape: List[Int] = [args]
    shape.extend(arrays.shape.copy())
    var fields = List[ResultArray]()
    var there = LentAnswers(call.there)
    call.pulled = _place(fields, there, call.there, "grad_args", dtype, shape)
    if call.elements > 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            ew_pull_host[W](call)
        else:
            ew_pull_device[W](call)
    there.give_into(fields)
    f5_mint(fields^, result)


def _pulled(minimum: Bool, a: FnIntPtr, q: FnIntPtr, where: String, result: Int) raises:
    """A gradient's arguments: x and the gradients given have one shape, that of the search's answer."""
    if a[unsafe_offset=_A_X] == 0 or a[unsafe_offset=_A_GRAD] == 0:
        raise Error("TypeError: " + where + ": x and grad_x are required")
    var arrays = _Arrays()
    arrays.add(_array(fn_array(a, q, _A_X, 10 * _A_X, 10 * _A_X + 9), 0), where)
    var shape = arrays.shape.copy()
    var valued = minimum and a[unsafe_offset=_A_GRAD_VALUE] != 0
    for k in range(2 if valued else 1):  # small-loop(grad_x, and grad_f_x)
        var slot = _A_GRAD + k
        var one = _array(fn_array(a, q, slot, 10 * slot, 10 * slot + 9), 1 + k)
        if one.dims != shape:
            raise Error("ValueError: " + where + ": " + ("grad_x" if k == 0 else "grad_f_x") + " has the shape of x, "
                        + f5_shape_text(shape) + ", got " + f5_shape_text(one.dims))
        arrays.add(one^, where)
    var args = _args(a, 3, arrays, where)
    if args == 0:
        raise Error("TypeError: " + where + ": args is required: the answer moves with nothing else")
    if arrays.shape != shape:
        raise Error("ValueError: " + where + ": x has the shape that init and args broadcast to, " + f5_shape_text(arrays.shape)
                    + " or more, got " + f5_shape_text(shape))
    # (of a program that calls functions of the library a minimum's gradient asks three evaluations an element: `ew_curve`)
    var program = _Program(q[unsafe_offset=_I_FUN], args, where, EW_CURVE_ASKS if minimum else 1)
    if arrays.wide:
        _pull[DType.uint64](minimum, valued, program, arrays, args, where, result)
    else:
        _pull[DType.float32](minimum, valued, program, arrays, args, where, result)


def elementwise_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.optimize.elementwise.v1" (module note)."""
    try:
        if na != EW_FN_ADDRESSES or np != EW_FN_INTS or nf != EW_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn elementwise entry: the request layout differs")
        if operation < 1 or operation >= EW_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn elementwise entry: unknown operation " + String(operation))
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var where = "mojolearn.optimize.elementwise." + _name(operation)
        if operation == EW_FN_FIND_ROOT:
            _searched(EW_ROOT, a, q, where, result)
        elif operation == EW_FN_FIND_MINIMUM:
            _searched(EW_MINIMUM, a, q, where, result)
        elif operation == EW_FN_BRACKET_ROOT:
            _searched(EW_BRACKET_ROOT, a, q, where, result)
        elif operation == EW_FN_BRACKET_MINIMUM:
            _searched(EW_BRACKET_MINIMUM, a, q, where, result)
        else:
            _pulled(operation == EW_FN_MINIMUM_VJP, a, q, where, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
