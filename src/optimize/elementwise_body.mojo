# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize.elementwise's FOUR SEARCHES AND THE TWO GRADIENTS, ONE ELEMENT AT A TIME (lane w1235): the bodies a device
thread and a turn of a host task run alike (optimize/elementwise_device.mojo, elementwise_host.mojo). Words:
optimize/elementwise_words.mojo.

    root       Chandrupatla, "A new hybrid quadratic/bisection algorithm for finding the zero of a nonlinear function without
               using derivatives", Advances in Engineering Software 28 (1997) 145: bisection, or the inverse parabola through three
               points where their places say it is monotone
    minimum    Chandrupatla, "An efficient quadratic fit-sectioning algorithm for minimization without derivatives", Computer
               Methods in Applied Mechanics and Engineering 152 (1998) 211: the parabola's minimum where two in a row agree,
               else a golden section of the larger interval
    brackets   scipy's searches: an end that moves away from a fixed point by a factor a step, or towards a limit by one

THE WORD W is float32, or a binary64 in 64 bits (usermodel/arith.mojo): one body, the same operations in the same order on the
host and on every device.

AN ELEMENT IS A STATE that names the abscissa it asks at next (SE_ASK). `ew_run` answers it and `_take` moves the state, for the
first points and for every later one: the kernel holds ONE copy of the program's evaluation, whatever the function. An element
that has ended returns at once, so its words are those it ended with, and no element reads another's.

THE GRADIENTS (docs/families/optimize.md derives them). F(x, t) = 0 gives dx = -(F_t / F_x) dt; the gradient of the least value
is 0 in x, so dx = -(f_xt / f_xx) dt, and the value itself moves by f_t dt. One reverse sweep of the program gives F_x and F_t;
one product of its Hessian with the direction x gives f_xx and f_xt.

A PROGRAM THAT CALLS THE LIBRARY (EV; optimize/points_asked_cells.mojo): `ew_run` and `ew_slope` are run twice, an evaluation at a
time: the first pass leaves the abscissa asked and stops, the second takes the answer and moves the state.

No launch, no allocation, no state of the module. Unsafe memory operations: pointer offsets inside an element's own words."""
from std.memory import bitcast
from core.d64_words import dfrom_f32
from core.width_words import (
    uabs, ueq, uflush, uge, ugt, uisnan, ule, ult, unan, uneg, uneg_inf, unum, upos_inf,
)
from optimize.elementwise_words import (
    BI_FACTOR, BI_XL0, BI_XMAX, BI_XMIN, BI_XR0, EG_AXES, EG_HEAD, ET_FATOL, ET_FRTOL, ET_XATOL, ET_XRTOL, EW_BRACKET_MINIMUM,
    EW_BRACKET_ROOT, EW_DONE, EW_GOES, EW_MINIMUM, EW_NO_END, EW_NO_FACTOR, EW_NO_SIGN, EW_NOT_FINITE, EW_NOT_ORDERED, EW_OTHER,
    EW_ROOT, IE_LEN, IE_LIMITED, IE_NFEV, IE_NIT, IE_PHASE, IE_SIDE, IE_SIDE_NIT, IE_STATE, IE_TURN, MI_FACTOR, MI_XL0, MI_XM0,
    MI_XMAX, MI_XMIN, MI_XR0, SE_ASK, SE_BEST, SE_BEST_F, SE_F1, SE_F2, SE_F3, SE_FACTOR, SE_FIXED, SE_FLOOR, SE_GROWTH, SE_LIMIT,
    SE_Q0, SE_SIDE, SE_STEP, SE_X1, SE_X2, SE_X3, SS_F, SS_FIXED, SS_LAST, SS_LAST_F, SS_LEN, SS_LIMIT, SS_STEP, SS_X, ew_own,
    ew_points,
)
from optimize.points_asked_cells import EV_ASK, EV_PLAN, pa_begin, pa_forward, pa_gradient, pa_rounded
from usermodel.arith import uadd, udiv, umul, usqrt, usub
from usermodel.eval import um_header, um_hessian_product, um_ref, um_value_grad
from usermodel.words import UH_D, UH_OUT, UH_SLOTS

comptime EIPtr = MutPointer[Int32, MutAnyOrigin]


# ---------------------------------------------------------------- words


@always_inline
def _half[W: DType]() -> Scalar[W]:
    return unum[W, 0.5]()


@always_inline
def _section[W: DType]() -> Scalar[W]:
    """2 - (1 + sqrt(5)) / 2: the smaller share of a golden section."""
    comptime if W == DType.uint64:
        comptime word = bitcast[DType.uint64](Float64(0.3819660112501051))  # (made at compile time: a Metal kernel holds no float64)
        return rebind[Scalar[W]](word)
    else:
        return rebind[Scalar[W]](Float32(0.3819660112501051))


@always_inline
def _finite[W: DType](x: Scalar[W]) -> Bool:
    return ult(uabs(x), upos_inf[W]())


@always_inline
def _unbounded[W: DType](x: Scalar[W]) -> Bool:
    return ueq(uabs(x), upos_inf[W]())


@always_inline
def _less_of[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return a if ule(a, b) else b


@always_inline
def _alike[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    """Whether a and b have one sign, two zeros included (numpy's sign(a) == sign(b); a NaN has none)."""
    var zero = unum[W, 0.0]()
    return (ugt(a, zero) and ugt(b, zero)) or (ult(a, zero) and ult(b, zero)) or (ueq(a, zero) and ueq(b, zero))


@always_inline
def _crossed[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    """Whether the function is 0 at one of two points, or somewhere between them."""
    var zero = unum[W, 0.0]()
    return (ugt(a, zero) and ult(b, zero)) or (ult(a, zero) and ugt(b, zero)) or ueq(a, zero) or ueq(b, zero)


@always_inline
def _given(given: Int, k: Int) -> Bool:
    return (given >> k) & 1 != 0


@always_inline
def _factor[W: DType](inp: MutPointer[Scalar[W], MutAnyOrigin], given: Int, k: Int) -> Scalar[W]:
    return inp[unsafe_offset=k] if _given(given, k) else unum[W, 2.0]()


@always_inline
def _low[W: DType](inp: MutPointer[Scalar[W], MutAnyOrigin], given: Int, k: Int) -> Scalar[W]:
    return inp[unsafe_offset=k] if _given(given, k) else uneg_inf[W]()


@always_inline
def _high[W: DType](inp: MutPointer[Scalar[W], MutAnyOrigin], given: Int, k: Int) -> Scalar[W]:
    return inp[unsafe_offset=k] if _given(given, k) else upos_inf[W]()


# ---------------------------------------------------------------- the arrays that broadcast


@always_inline
def ew_spread[W: DType, D: DType](src: MutPointer[Scalar[D], MutAnyOrigin], dst: MutPointer[Scalar[W], MutAnyOrigin],
                                  geometry: MutPointer[Int64, MutAnyOrigin], source: Int, word: Int, stride: Int, element: Int,
                                  u: Int):
    """Element `element`'s number of the call's array `source` (EG_*: its strides), into word `word` of the unit's `stride`
    inputs: a float32 flushed, or widened where the call runs in float64."""
    var rest = element
    var at = 0
    var axis = Int(geometry[unsafe_offset=0]) - 1
    while axis >= 0:  # small-loop(the axes, the last first)
        var extent = Int(geometry[unsafe_offset=1 + axis])
        var up = rest // extent
        at += (rest - up * extent) * Int(geometry[unsafe_offset=EG_HEAD + EG_AXES * source + axis])
        rest = up
        axis -= 1
    var v = src[unsafe_offset=at]
    comptime if D == W:
        dst[unsafe_offset=u * stride + word] = uflush(rebind[Scalar[W]](v))
    else:
        dst[unsafe_offset=u * stride + word] = rebind[Scalar[W]](dfrom_f32(rebind[Float32](v)))


# ---------------------------------------------------------------- the root


@always_inline
def _root_next[W: DType](prm: MutPointer[Scalar[W], MutAnyOrigin], st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr,
                         limit: Int):
    """Whether the element has ended ([1] Figure 1, the second diamond), else the next abscissa (Equation 1)."""
    var x1 = st[unsafe_offset=SE_X1]
    var f1 = st[unsafe_offset=SE_F1]
    var x2 = st[unsafe_offset=SE_X2]
    var f2 = st[unsafe_offset=SE_F2]
    var first = ult(uabs(f1), uabs(f2))
    var best = x1 if first else x2
    var best_f = f1 if first else f2
    var state = EW_GOES
    var apart = uabs(usub(x2, x1))
    var tol = uadd(umul(uabs(best), prm[unsafe_offset=ET_XRTOL]), prm[unsafe_offset=ET_XATOL])
    if ule(uabs(best_f), st[unsafe_offset=SE_FLOOR]):
        state = EW_DONE
    elif _alike(f1, f2):
        state = EW_NO_SIGN
    elif not (_finite(x1) and _finite(x2)) or (uisnan(f1) and uisnan(f2)):  # (beside one NaN the search goes on, as scipy's)
        state = EW_NOT_FINITE
    elif ult(apart, tol):
        state = EW_DONE
    if state == EW_NO_SIGN or state == EW_NOT_FINITE:
        best = unan[W]()
        best_f = unan[W]()
    st[unsafe_offset=SE_BEST] = best
    st[unsafe_offset=SE_BEST_F] = best_f
    var nit = Int(iw[unsafe_offset=IE_NIT])
    if state == EW_GOES and nit >= limit:
        state = EW_NO_END
    iw[unsafe_offset=IE_STATE] = Int32(state)
    if state != EW_GOES:
        return
    var one = unum[W, 1.0]()
    var t = _half[W]()
    if nit > 0:
        var x3 = st[unsafe_offset=SE_X3]
        var f3 = st[unsafe_offset=SE_F3]
        var xi = udiv(usub(x1, x2), usub(x3, x2))
        var phi = udiv(usub(f1, f2), usub(f3, f2))
        if ult(usub(one, usqrt(usub(one, xi))), phi) and ult(phi, usqrt(xi)):
            var alpha = udiv(usub(x3, x1), usub(x2, x1))
            var near = udiv(umul(udiv(f1, usub(f1, f2)), f3), usub(f3, f2))
            var far = udiv(umul(udiv(umul(alpha, f1), usub(f3, f1)), f2), usub(f2, f3))
            var parabola = usub(near, far)
            if not uisnan(parabola):
                t = parabola
        var least = udiv(umul(_half[W](), tol), apart)
        var most = usub(one, least)
        if ult(t, least):
            t = least
        if ugt(t, most):
            t = most
    st[unsafe_offset=SE_ASK] = uadd(x1, umul(t, usub(x2, x1)))


@always_inline
def _root_take[W: DType](prm: MutPointer[Scalar[W], MutAnyOrigin], st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr,
                         x: Scalar[W], f: Scalar[W], limit: Int):
    var phase = Int(iw[unsafe_offset=IE_PHASE])
    if phase == 0:  # f(xl)
        st[unsafe_offset=SE_F1] = f
        st[unsafe_offset=SE_ASK] = st[unsafe_offset=SE_X2]
        iw[unsafe_offset=IE_PHASE] = Int32(1)
        return
    if phase == 1:  # f(xr)
        st[unsafe_offset=SE_F2] = f
        var floor = prm[unsafe_offset=ET_FATOL]
        var share = prm[unsafe_offset=ET_FRTOL]
        if ugt(share, unum[W, 0.0]()):
            var least = _less_of(uabs(st[unsafe_offset=SE_F1]), uabs(f))
            if uisnan(least):  # (f(xr) is no number: the share is of the end where f is one)
                least = uabs(st[unsafe_offset=SE_F1])
            floor = uadd(floor, umul(share, least))
        st[unsafe_offset=SE_FLOOR] = floor
        iw[unsafe_offset=IE_PHASE] = Int32(2)
    else:  # ([1] Figure 1, the first diamond)
        var f1 = st[unsafe_offset=SE_F1]
        if _alike(f, f1):
            st[unsafe_offset=SE_X3] = st[unsafe_offset=SE_X1]
            st[unsafe_offset=SE_F3] = f1
        else:
            st[unsafe_offset=SE_X3] = st[unsafe_offset=SE_X2]
            st[unsafe_offset=SE_F3] = st[unsafe_offset=SE_F2]
            st[unsafe_offset=SE_X2] = st[unsafe_offset=SE_X1]
            st[unsafe_offset=SE_F2] = f1
        st[unsafe_offset=SE_X1] = x
        st[unsafe_offset=SE_F1] = f
        iw[unsafe_offset=IE_NIT] += Int32(1)
    _root_next[W](prm, st, iw, limit)


# ---------------------------------------------------------------- the minimum


@always_inline
def _swap[W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], a: Int, b: Int):
    """Points a and b (their abscissas' words; the values stand behind them) exchanged."""
    for k in range(2):  # small-loop(the abscissa and the value)
        var held = st[unsafe_offset=a + k]
        st[unsafe_offset=a + k] = st[unsafe_offset=b + k]
        st[unsafe_offset=b + k] = held


@always_inline
def _copy_point[W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], a: Int, b: Int):
    """Point b's words into point a's."""
    st[unsafe_offset=a] = st[unsafe_offset=b]
    st[unsafe_offset=a + 1] = st[unsafe_offset=b + 1]


@always_inline
def _minimum_next[W: DType](prm: MutPointer[Scalar[W], MutAnyOrigin], st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr,
                            limit: Int):
    """Whether the element has ended ([2] Equations 8 to 11), else the next abscissa (Section 3)."""
    var two = unum[W, 2.0]()
    var state = EW_GOES
    if ugt(st[unsafe_offset=SE_F2], st[unsafe_offset=SE_F1]) or ugt(st[unsafe_offset=SE_F2], st[unsafe_offset=SE_F3]):
        state = EW_NO_SIGN
    else:
        for k in range(SE_X1, SE_F3 + 1):  # small-loop(the three points)
            if not _finite(st[unsafe_offset=k]):
                state = EW_NOT_FINITE
    if state != EW_GOES:
        st[unsafe_offset=SE_X2] = unan[W]()
        st[unsafe_offset=SE_F2] = unan[W]()
        iw[unsafe_offset=IE_STATE] = Int32(state)
        return
    var x2 = st[unsafe_offset=SE_X2]
    var f2 = st[unsafe_offset=SE_F2]
    if ult(uabs(usub(st[unsafe_offset=SE_X3], x2)), uabs(usub(x2, st[unsafe_offset=SE_X1]))):
        _swap[W](st, SE_X1, SE_X3)  # (the interval from 2 to 3 is the larger one)
    var x1 = st[unsafe_offset=SE_X1]
    var f1 = st[unsafe_offset=SE_F1]
    var x3 = st[unsafe_offset=SE_X3]
    var f3 = st[unsafe_offset=SE_F3]
    var x21 = usub(x2, x1)
    var x32 = usub(x3, x2)
    var tol = uadd(umul(uabs(x2), prm[unsafe_offset=ET_XRTOL]), prm[unsafe_offset=ET_XATOL])
    var flat = uadd(umul(uabs(f2), prm[unsafe_offset=ET_FRTOL]), prm[unsafe_offset=ET_FATOL])
    if ule(uabs(x32), umul(two, tol)) or ule(uadd(usub(f1, umul(two, f2)), f3), umul(two, flat)):
        iw[unsafe_offset=IE_STATE] = Int32(EW_DONE)
        return
    if Int(iw[unsafe_offset=IE_NIT]) >= limit:
        iw[unsafe_offset=IE_STATE] = Int32(EW_NO_END)
        return
    var a = umul(x21, usub(f3, f2))
    var b = umul(x32, usub(f1, f2))
    var c = udiv(a, uadd(a, b))
    var q1 = umul(_half[W](), uadd(uadd(umul(c, usub(x1, x3)), x2), x3))
    var x: Scalar[W]
    if ult(uabs(usub(q1, st[unsafe_offset=SE_Q0])), umul(_half[W](), uabs(x21))):
        x = q1
        if ule(uabs(usub(q1, x2)), tol):  # (too near to x2 to tell: a tolerance away from it, in the larger interval)
            x = uadd(x2, tol) if ugt(x32, unum[W, 0.0]()) else usub(x2, tol)
    else:
        x = uadd(x2, umul(_section[W](), x32))
    st[unsafe_offset=SE_Q0] = q1
    st[unsafe_offset=SE_ASK] = x


@always_inline
def _minimum_take[W: DType](prm: MutPointer[Scalar[W], MutAnyOrigin], st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr,
                            x: Scalar[W], f: Scalar[W], limit: Int):
    var phase = Int(iw[unsafe_offset=IE_PHASE])
    if phase < 3:  # f(xl), f(xm), f(xr)
        st[unsafe_offset=SE_F1 + 2 * phase] = f
        iw[unsafe_offset=IE_PHASE] = Int32(phase + 1)
        if phase < 2:
            st[unsafe_offset=SE_ASK] = st[unsafe_offset=SE_X1 + 2 * (phase + 1)]
            return
        # the three points in order
        if ugt(st[unsafe_offset=SE_X1], st[unsafe_offset=SE_X2]):
            _swap[W](st, SE_X1, SE_X2)
        if ugt(st[unsafe_offset=SE_X2], st[unsafe_offset=SE_X3]):
            _swap[W](st, SE_X2, SE_X3)
        if ugt(st[unsafe_offset=SE_X1], st[unsafe_offset=SE_X2]):
            _swap[W](st, SE_X1, SE_X2)
        st[unsafe_offset=SE_Q0] = st[unsafe_offset=SE_X3]
    else:
        var x2 = st[unsafe_offset=SE_X2]
        var beyond = _alike(usub(x, x2), usub(st[unsafe_offset=SE_X3], x2))  # x stands between 2 and 3
        if ugt(f, st[unsafe_offset=SE_F2]):
            var end = SE_X3 if beyond else SE_X1
            st[unsafe_offset=end] = x
            st[unsafe_offset=end + 1] = f
        else:
            _copy_point[W](st, SE_X1 if beyond else SE_X3, SE_X2)
            st[unsafe_offset=SE_X2] = x
            st[unsafe_offset=SE_F2] = f
        iw[unsafe_offset=IE_NIT] += Int32(1)
    _minimum_next[W](prm, st, iw, limit)


# ---------------------------------------------------------------- the bracket of a root


@always_inline
def _side(s: Int) -> Int:
    return SE_SIDE + s * SS_LEN


@always_inline
def _side_open[W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], s: Int, x: Scalar[W], fixed: Scalar[W], bound: Scalar[W]):
    var at = _side(s)
    st[unsafe_offset=at + SS_X] = x
    st[unsafe_offset=at + SS_LAST] = fixed
    st[unsafe_offset=at + SS_FIXED] = fixed
    st[unsafe_offset=at + SS_LIMIT] = bound
    st[unsafe_offset=at + SS_STEP] = usub(x, fixed) if _unbounded(bound) else usub(bound, x)


@always_inline
def _side_ask[W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr, s: Int):
    """Side s's next end: a factor farther from its fixed point, or a factor nearer to its limit."""
    var at = _side(s)
    var bound = st[unsafe_offset=at + SS_LIMIT]
    var factor = st[unsafe_offset=SE_FACTOR]
    var step = st[unsafe_offset=at + SS_STEP]
    var x: Scalar[W]
    if _unbounded(bound):
        step = umul(step, factor)
        x = uadd(st[unsafe_offset=at + SS_FIXED], step)
    else:
        step = udiv(step, factor)
        x = usub(bound, step)
    st[unsafe_offset=at + SS_STEP] = step
    st[unsafe_offset=SE_ASK] = x
    iw[unsafe_offset=IE_TURN] = Int32(s)


@always_inline
def _bracket_root_take[W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr, x: Scalar[W], f: Scalar[W], limit: Int):
    var left = _side(0)
    var right = _side(1)
    var phase = Int(iw[unsafe_offset=IE_PHASE])
    if phase == 0:  # f(xl0)
        st[unsafe_offset=left + SS_F] = f
        st[unsafe_offset=right + SS_LAST_F] = f
        st[unsafe_offset=SE_ASK] = st[unsafe_offset=right + SS_X]
        iw[unsafe_offset=IE_PHASE] = Int32(1)
        return
    if phase == 1:  # f(xr0)
        st[unsafe_offset=right + SS_F] = f
        st[unsafe_offset=left + SS_LAST_F] = f
        iw[unsafe_offset=IE_PHASE] = Int32(2)
    else:
        var s = Int(iw[unsafe_offset=IE_TURN])
        var at = _side(s)
        st[unsafe_offset=at + SS_LAST] = st[unsafe_offset=at + SS_X]
        st[unsafe_offset=at + SS_LAST_F] = st[unsafe_offset=at + SS_F]
        st[unsafe_offset=at + SS_X] = x
        st[unsafe_offset=at + SS_F] = f
        iw[unsafe_offset=IE_SIDE_NIT + s] += Int32(1)
        if s == 0 and Int(iw[unsafe_offset=IE_SIDE + 1]) == EW_GOES:
            _side_ask[W](st, iw, 1)  # (both sides move before either is judged)
            return
    for s in range(2):  # small-loop(the two sides)
        if Int(iw[unsafe_offset=IE_SIDE + s]) == EW_GOES and _crossed(st[unsafe_offset=_side(s) + SS_F],
                                                                      st[unsafe_offset=_side(s) + SS_LAST_F]):
            iw[unsafe_offset=IE_SIDE + s] = Int32(EW_DONE)
    var asks = -1  # the first side that goes on
    for s in range(2):  # small-loop(the two sides)
        if Int(iw[unsafe_offset=IE_SIDE + s]) != EW_GOES:
            continue
        var at = _side(s)
        var state = EW_GOES
        if Int(iw[unsafe_offset=IE_SIDE + 1 - s]) == EW_DONE:
            state = EW_OTHER
        elif ueq(st[unsafe_offset=at + SS_X], st[unsafe_offset=at + SS_LIMIT]):
            state = EW_NO_SIGN
        elif not (_finite(st[unsafe_offset=at + SS_X]) and _finite(st[unsafe_offset=at + SS_F])):
            state = EW_NOT_FINITE
        elif Int(iw[unsafe_offset=IE_SIDE_NIT + s]) >= limit:
            state = EW_NO_END
        iw[unsafe_offset=IE_SIDE + s] = Int32(state)
        if state == EW_GOES and asks < 0:
            asks = s
    if asks >= 0:
        _side_ask[W](st, iw, asks)
        return
    var ended = Int(iw[unsafe_offset=IE_SIDE])
    iw[unsafe_offset=IE_STATE] = Int32(EW_DONE) if ended == EW_DONE else iw[unsafe_offset=IE_SIDE + 1]
    var of_left = iw[unsafe_offset=IE_SIDE_NIT]
    var of_right = iw[unsafe_offset=IE_SIDE_NIT + 1]
    iw[unsafe_offset=IE_NIT] = of_left if of_left > of_right else of_right


# ---------------------------------------------------------------- the bracket of a minimum


@always_inline
def _bracket_minimum_take[W: DType](inp: MutPointer[Scalar[W], MutAnyOrigin], st: MutPointer[Scalar[W], MutAnyOrigin],
                                    iw: EIPtr, x: Scalar[W], f: Scalar[W], given: Int, limit: Int):
    var phase = Int(iw[unsafe_offset=IE_PHASE])
    if phase < 3:  # f(xl0), f(xm0), f(xr0)
        st[unsafe_offset=SE_F1 + 2 * phase] = f
        iw[unsafe_offset=IE_PHASE] = Int32(phase + 1)
        if phase < 2:
            st[unsafe_offset=SE_ASK] = st[unsafe_offset=SE_X1 + 2 * (phase + 1)]
            return
        # from here on the search goes from point 1 to point 3, downhill
        var turned = ult(st[unsafe_offset=SE_F1], st[unsafe_offset=SE_F3])
        if turned:
            _swap[W](st, SE_X1, SE_X3)
        var bound = _low[W](inp, given, MI_XMIN) if turned else _high[W](inp, given, MI_XMAX)
        var factor = _factor[W](inp, given, MI_FACTOR)
        var last = st[unsafe_offset=SE_X3]
        var limited = not _unbounded(bound)
        st[unsafe_offset=SE_FIXED] = last
        st[unsafe_offset=SE_LIMIT] = bound
        st[unsafe_offset=SE_STEP] = usub(bound, last) if limited else usub(last, st[unsafe_offset=SE_X2])
        st[unsafe_offset=SE_GROWTH] = udiv(unum[W, 1.0](), factor) if limited else factor
        iw[unsafe_offset=IE_LIMITED] = Int32(1) if limited else Int32(0)
    else:
        _copy_point[W](st, SE_X1, SE_X2)
        _copy_point[W](st, SE_X2, SE_X3)
        st[unsafe_offset=SE_X3] = x
        st[unsafe_offset=SE_F3] = f
        iw[unsafe_offset=IE_NIT] += Int32(1)
    var f1 = st[unsafe_offset=SE_F1]
    var f2 = st[unsafe_offset=SE_F2]
    var x3 = st[unsafe_offset=SE_X3]
    var f3 = st[unsafe_offset=SE_F3]
    var bound = st[unsafe_offset=SE_LIMIT]
    var state = EW_GOES
    if Int(iw[unsafe_offset=IE_SIDE]) != 0:
        state = EW_NOT_ORDERED
    elif (uge(f1, f2) and ugt(f3, f2)) or (ugt(f1, f2) and uge(f3, f2)):
        state = EW_DONE
    elif ueq(x3, bound):
        state = EW_NO_SIGN
    elif not (_finite(x3) and _finite(f3)):
        state = EW_NOT_FINITE
    elif Int(iw[unsafe_offset=IE_NIT]) >= limit:
        state = EW_NO_END
    iw[unsafe_offset=IE_STATE] = Int32(state)
    if state != EW_GOES:
        return
    var step = umul(st[unsafe_offset=SE_STEP], st[unsafe_offset=SE_GROWTH])
    st[unsafe_offset=SE_STEP] = step
    if Int(iw[unsafe_offset=IE_LIMITED]) == 0:
        st[unsafe_offset=SE_ASK] = uadd(st[unsafe_offset=SE_FIXED], step)
        return
    var near = usub(bound, step)
    st[unsafe_offset=SE_ASK] = bound if ueq(near, x3) else near  # (no room left before the limit: the limit itself)


# ---------------------------------------------------------------- an element's start, its launches, its answer


@always_inline
def _open[KIND: Int, W: DType](inp: MutPointer[Scalar[W], MutAnyOrigin], st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr,
                               given: Int):
    """The state before the first evaluation."""
    for k in range(IE_LEN):  # small-loop(the element's ints)
        iw[unsafe_offset=k] = Int32(0)
    iw[unsafe_offset=IE_STATE] = Int32(EW_GOES)
    comptime if KIND == EW_ROOT or KIND == EW_MINIMUM:
        for k in range(ew_points(KIND)):  # small-loop(the bracket's points)
            st[unsafe_offset=SE_X1 + 2 * k] = inp[unsafe_offset=k]
        st[unsafe_offset=SE_ASK] = inp[unsafe_offset=0]
    elif KIND == EW_BRACKET_ROOT:
        var xl = inp[unsafe_offset=BI_XL0]
        var low = _low[W](inp, given, BI_XMIN)
        var high = _high[W](inp, given, BI_XMAX)
        # an end not given: a unit away, or an eighth of the room to the limit where that is less
        var xr = inp[unsafe_offset=BI_XR0] if _given(given, BI_XR0) else uadd(
            xl, _less_of(udiv(usub(high, xl), unum[W, 8.0]()), unum[W, 1.0]()))
        var factor = _factor[W](inp, given, BI_FACTOR)
        if not ugt(factor, unum[W, 1.0]()):
            iw[unsafe_offset=IE_STATE] = Int32(EW_NO_FACTOR)
            return
        st[unsafe_offset=SE_FACTOR] = factor
        _side_open[W](st, 0, xl, xr, low)
        _side_open[W](st, 1, xr, xl, high)
        var ordered = ule(low, xl) and ult(xl, xr) and ule(xr, high)
        for s in range(2):  # small-loop(the two sides)
            iw[unsafe_offset=IE_SIDE + s] = Int32(EW_GOES) if ordered else Int32(EW_NOT_ORDERED)
        st[unsafe_offset=SE_ASK] = xl
    else:
        var xm = inp[unsafe_offset=MI_XM0]
        var low = _low[W](inp, given, MI_XMIN)
        var high = _high[W](inp, given, MI_XMAX)
        if not ugt(_factor[W](inp, given, MI_FACTOR), unum[W, 1.0]()):
            iw[unsafe_offset=IE_STATE] = Int32(EW_NO_FACTOR)
            return
        # an end not given: half a unit away, or a sixteenth of the room to the limit where that is less
        var sixteen = unum[W, 16.0]()
        var xl = inp[unsafe_offset=MI_XL0] if _given(given, MI_XL0) else usub(
            xm, _less_of(udiv(usub(xm, low), sixteen), _half[W]()))
        var xr = inp[unsafe_offset=MI_XR0] if _given(given, MI_XR0) else uadd(
            xm, _less_of(udiv(usub(high, xm), sixteen), _half[W]()))
        st[unsafe_offset=SE_X1] = xl
        st[unsafe_offset=SE_X2] = xm
        st[unsafe_offset=SE_X3] = xr
        var ordered = ule(low, xl) and ult(xl, xm) and ult(xm, xr) and ule(xr, high)
        iw[unsafe_offset=IE_SIDE] = Int32(0) if ordered else Int32(1)
        st[unsafe_offset=SE_ASK] = xl


@always_inline
def ew_run[KIND: Int, W: DType, EV: Int = EV_PLAN](
    plan: MutPointer[Scalar[W], MutAnyOrigin], prm: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
    st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr, scr: MutPointer[Scalar[W], MutAnyOrigin], args: Int, given: Int, limit: Int,
    turns: Int, start: Bool) -> Int:
    """At most `turns` evaluations of one element, from its start or from where it stopped: its state then. The program's
    inputs hold the first words of its scratch in order (usermodel/lower.mojo), and no instruction writes them: args'
    numbers are loaded once. (EV_ASK and EV_TAKE: one evaluation, `turns` 1; the element's start is the asking pass's.)"""
    comptime if EV == EV_ASK:
        pa_begin[W](plan, scr, 1)
    if start:
        _open[KIND, W](inp, st, iw, given)
    if Int(iw[unsafe_offset=IE_STATE]) != EW_GOES:
        return Int(iw[unsafe_offset=IE_STATE])
    comptime own = ew_own(KIND)
    for k in range(args):  # small-loop(the program's inputs after x)
        scr[unsafe_offset=1 + k] = inp[unsafe_offset=own + k]
    var y = um_ref[W](plan, scr, um_header[W](plan, UH_OUT))
    for _ in range(turns):  # driver-loop: over the element's evaluations
        var x = st[unsafe_offset=SE_ASK]
        scr[unsafe_offset=0] = x
        pa_forward[EV, W](plan, scr, 0)
        comptime if EV == EV_ASK:
            break
        var f = uflush(y[unsafe_offset=0])
        iw[unsafe_offset=IE_NFEV] += Int32(1)
        comptime if KIND == EW_ROOT:
            _root_take[W](prm, st, iw, x, f, limit)
        elif KIND == EW_MINIMUM:
            _minimum_take[W](prm, st, iw, x, f, limit)
        elif KIND == EW_BRACKET_ROOT:
            _bracket_root_take[W](st, iw, x, f, limit)
        else:
            _bracket_minimum_take[W](inp, st, iw, x, f, given, limit)
        if Int(iw[unsafe_offset=IE_STATE]) != EW_GOES:
            break
    return Int(iw[unsafe_offset=IE_STATE])


@always_inline
def _published[W: DType](x: Scalar[W]) -> Scalar[W]:
    """A word as the caller reads it: one NaN on every device."""
    return unan[W]() if uisnan(x) else x


@always_inline
def ew_publish[KIND: Int, W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr, found: MutPointer[Scalar[W], MutAnyOrigin],
                                    value: MutPointer[Scalar[W], MutAnyOrigin], bracket: MutPointer[Scalar[W], MutAnyOrigin],
                                    there: MutPointer[Scalar[W], MutAnyOrigin], status: EIPtr, nit: EIPtr, nfev: EIPtr,
                                    success: MutPointer[UInt8, MutAnyOrigin], element: Int, elements: Int):
    """One element's answer into the call's arrays. The bracket's points ascend, and stand one behind another along the
    first axis: point k of element e at k `elements` + e."""
    comptime points = ew_points(KIND)
    var state = iw[unsafe_offset=IE_STATE]
    status[unsafe_offset=element] = state
    success[unsafe_offset=element] = UInt8(1) if Int(state) == EW_DONE else UInt8(0)
    nit[unsafe_offset=element] = iw[unsafe_offset=IE_NIT]
    nfev[unsafe_offset=element] = iw[unsafe_offset=IE_NFEV]
    comptime if KIND == EW_ROOT:
        found[unsafe_offset=element] = _published(st[unsafe_offset=SE_BEST])
        value[unsafe_offset=element] = _published(st[unsafe_offset=SE_BEST_F])
        if not ult(st[unsafe_offset=SE_X1], st[unsafe_offset=SE_X2]):
            _swap[W](st, SE_X1, SE_X2)
    elif KIND == EW_MINIMUM or KIND == EW_BRACKET_MINIMUM:
        comptime if KIND == EW_MINIMUM:
            found[unsafe_offset=element] = _published(st[unsafe_offset=SE_X2])
            value[unsafe_offset=element] = _published(st[unsafe_offset=SE_F2])
        if ugt(st[unsafe_offset=SE_X1], st[unsafe_offset=SE_X3]):
            _swap[W](st, SE_X1, SE_X3)
    else:
        # the narrowest interval that holds a change of sign, the left one of two alike; without one, all that was searched
        var left = _side(0)
        var right = _side(1)
        var of_left = Int(iw[unsafe_offset=IE_SIDE]) == EW_DONE
        var of_right = Int(iw[unsafe_offset=IE_SIDE + 1]) == EW_DONE
        var takes_left = of_left and (not of_right or ule(usub(st[unsafe_offset=left + SS_LAST], st[unsafe_offset=left + SS_X]),
                                                          usub(st[unsafe_offset=right + SS_X], st[unsafe_offset=right + SS_LAST])))
        var low = right + SS_LAST if of_right and not takes_left else left + SS_X
        var high = left + SS_LAST if takes_left else right + SS_X
        var xl = st[unsafe_offset=low]
        var fl = st[unsafe_offset=low + 1]
        var xr = st[unsafe_offset=high]
        var fr = st[unsafe_offset=high + 1]
        st[unsafe_offset=SE_X1] = xl  # (words of the leftward search: all four are read before)
        st[unsafe_offset=SE_F1] = fl
        st[unsafe_offset=SE_X2] = xr
        st[unsafe_offset=SE_F2] = fr
    for k in range(points):  # small-loop(the bracket's points)
        bracket[unsafe_offset=k * elements + element] = _published(st[unsafe_offset=SE_X1 + 2 * k])
        there[unsafe_offset=k * elements + element] = _published(st[unsafe_offset=SE_F1 + 2 * k])


# ---------------------------------------------------------------- the gradients


@always_inline
def ew_pull_words(slots: Int, unknowns: Int) -> Int:
    """The words one element's gradient works in: the program's values and adjoints, their tangents, and four vectors of the
    program's inputs."""
    return 4 * slots + 4 * unknowns


@always_inline
def ew_slope[W: DType, EV: Int = EV_PLAN](plan: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
                                          ws: MutPointer[Scalar[W], MutAnyOrigin], args: Int):
    """The first half of one element's gradient: the program's own gradient at (x, args), kept in the element's words with
    the evaluation it came from. The element's inputs are x, the gradient given in x, the one given in f(x), then args'
    numbers. A launch of its own: beside the Hessian's product the kernel would hold every sweep of the evaluator."""
    var at = ws.unsafe_offset(4 * um_header[W](plan, UH_SLOTS))
    at[unsafe_offset=0] = inp[unsafe_offset=0]
    for k in range(args):  # small-loop(the program's inputs after x)
        at[unsafe_offset=1 + k] = inp[unsafe_offset=3 + k]
    comptime if EV == EV_PLAN:
        _ = um_value_grad[W](plan, ws, at, at.unsafe_offset(um_header[W](plan, UH_D)))
    elif EV == EV_ASK:
        pa_begin[W](plan, ws, 1)
        for k in range(1 + args):  # small-loop(the program's inputs)
            ws[unsafe_offset=k] = at[unsafe_offset=k]
        pa_forward[EV, W](plan, ws, 0)
    else:
        var slope = pa_gradient[W](plan, ws, 0)
        for k in range(1 + args):  # small-loop(the program's inputs)
            at[unsafe_offset=1 + args + k] = slope[unsafe_offset=k]


#: the evaluations a minimum's gradient asks of a program that calls functions of the library (`ew_curve`)
comptime EW_CURVE_ASKS = 3


@always_inline
def ew_curve[W: DType, EV: Int](plan: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
                                ws: MutPointer[Scalar[W], MutAnyOrigin], args: Int):
    """`ew_slope` of a minimum whose program calls functions of the library (lane w1265): its gradient at (x, args) and, for the slope of
    f' in every input, which `um_hessian_product` gives of an ordinary program, the difference of its gradients at x + h and x - h over
    their distance, h = eps^(1/3) max(1, |x|) of float32, the numbers a replay answers in: about four digits. The three are one launch's
    evaluations (EW_CURVE_ASKS). The first is read where a gradient in f(x) was given."""
    var unknowns = 1 + args
    var at = ws.unsafe_offset(4 * um_header[W](plan, UH_SLOTS))
    var x = inp[unsafe_offset=0]
    var one = unum[W, 1.0]()
    var size = uneg(x) if ult(x, unum[W, 0.0]()) else x
    var h = umul(unum[W, 4.92156660115185e-03](), size if ugt(size, one) else one)
    var above = pa_rounded[W](uadd(x, h))
    var below = pa_rounded[W](usub(x, h))
    comptime if EV == EV_ASK:
        pa_begin[W](plan, ws, EW_CURVE_ASKS)
        for turn in range(EW_CURVE_ASKS):  # small-loop(the three evaluations)
            ws[unsafe_offset=0] = x if turn == 0 else (above if turn == 1 else below)
            for k in range(args):  # small-loop(the program's inputs after x)
                ws[unsafe_offset=1 + k] = inp[unsafe_offset=3 + k]
            pa_forward[EV, W](plan, ws, turn)
    else:
        var here = pa_gradient[W](plan, ws, 0)
        var up = pa_gradient[W](plan, ws, 1)
        var down = pa_gradient[W](plan, ws, 2)
        var width = usub(above, below)
        for k in range(unknowns):  # small-loop(the program's inputs)
            at[unsafe_offset=unknowns + k] = here[unsafe_offset=k]
            at[unsafe_offset=3 * unknowns + k] = udiv(usub(up[unsafe_offset=k], down[unsafe_offset=k]), width)


@always_inline
def ew_pull[MINIMUM: Bool, W: DType, ASKS: Bool = False](plan: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
                                     ws: MutPointer[Scalar[W], MutAnyOrigin], args: Int, valued: Bool,
                                     dst: MutPointer[Scalar[W], MutAnyOrigin], element: Int, elements: Int):
    """The second half, after `ew_slope`: the element's gradient in args' numbers (module note), number k at k `elements` +
    element of dst. `valued`: a gradient in f(x) was given (the minimum's alone). A given gradient of 0 gives 0, whatever
    the slope there: an element that found nothing is left out that way."""
    var zero = unum[W, 0.0]()
    var slots = um_header[W](plan, UH_SLOTS)
    var unknowns = um_header[W](plan, UH_D)
    var slope = ws.unsafe_offset(4 * slots + unknowns)
    var along = slope.unsafe_offset(unknowns)
    var curve = along.unsafe_offset(unknowns)
    var given = inp[unsafe_offset=1]
    var of_x = slope
    comptime if MINIMUM:
        comptime if not ASKS:  # (`ew_curve` has left the curve of a program that calls functions of the library)
            for k in range(unknowns):  # small-loop(the program's inputs)
                along[unsafe_offset=k] = unum[W, 1.0]() if k == 0 else zero
            um_hessian_product[W](plan, ws, ws.unsafe_offset(2 * slots), along, curve)
        of_x = curve
    var share = zero
    if not ueq(given, zero):
        share = uneg(udiv(given, of_x[unsafe_offset=0]))
    for k in range(args):  # small-loop(the program's inputs after x)
        var g = zero if ueq(given, zero) else umul(share, of_x[unsafe_offset=1 + k])
        comptime if MINIMUM:
            if valued and not ueq(inp[unsafe_offset=2], zero):
                g = uadd(g, umul(inp[unsafe_offset=2], slope[unsafe_offset=1 + k]))
        dst[unsafe_offset=k * elements + element] = _published(g)
