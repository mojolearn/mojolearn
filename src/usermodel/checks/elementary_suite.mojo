# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The evaluator's comparison, choice, log1p, expm1, arctan, arcsin and tan (usermodel/elementary.mojo; lane w1474), in both words: the value, the
slope by the reverse sweep, the slope by the forward one and the second derivative of each function at 1/2, against its closed form there; the truth
of the six comparisons, a NaN and a number below the normal ones among them; a choice's value, gradient and what it must not let through. The
entry is checks/native_tests/usermodel_check.mojo."""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from autograd.program_literals import ProgramLiterals
from core.elementary_words import EW_ARCSIN, EW_ARCTAN, EW_COUNT, EW_EXPM1, uelementary
from core.width_words import unum
from core.d64_words import dv, dw
from usermodel.elementary import OPS_ARCSIN, OPS_ARCTAN, OPS_EXPM1, OPS_LOG1P, OPS_TAN
from usermodel.eval import um_hessian_product, um_jacobian_column, um_value, um_value_grad
from usermodel.lower import um_lower_record_wide, um_plan_header, um_widen_plan
from usermodel.words import UH_SLOTS

comptime _P[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]


def _at[W: DType](values: List[Scalar[W]]) -> _P[W]:
    return values.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _word[W: DType](x: Float64) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(x))
    else:
        return rebind[Scalar[W]](Float32(x))


def _number[W: DType](x: Scalar[W]) -> Float64:
    comptime if W == DType.uint64:
        return dv(rebind[UInt64](x))
    else:
        return Float64(rebind[Float32](x))


def _plan[W: DType](xi: List[Int64], what: String) raises -> List[Scalar[W]]:
    """The plan of a record without numbers, in the word W."""
    var wide = ProgramLiterals()
    var plan = um_lower_record_wide(xi, List[Float32](), List[Float32](), what, ProgramLiterals(), wide)
    var made = List[Scalar[W]]()
    comptime if W == DType.uint64:
        var words = um_widen_plan(plan, wide)
        for e in range(len(words)):  # small-loop(a plan's words)
            made.append(rebind[Scalar[W]](words[e]))
    else:
        for e in range(len(plan)):  # small-loop(a plan's words)
            made.append(rebind[Scalar[W]](plan[e]))
    return made^


def _slots(xi: List[Int64]) raises -> Int:
    var wide = ProgramLiterals()
    return um_plan_header(um_lower_record_wide(xi, List[Float32](), List[Float32](), "slots", ProgramLiterals(), wide), UH_SLOTS)


def _near(what: String, got: Float64, want: Float64, tol: Float64) raises:
    require(abs(got - want) <= tol * max(1.0, abs(want)), what + ": " + String(got) + " for " + String(want))


def _function[W: DType](code: Int, name: String, value: Float64, slope: Float64, curve: Float64, tol: Float64) raises:
    """f at 1/2: one input of one number, one operation, its answer."""
    var xi: List[Int64] = [1, 1, 1, 1, 0, 1, Int64(code), 1, 0, 0, 0, 1, 1, 1, 1]
    var plan = _plan[W](xi, name)
    var slots = _slots(xi)
    var scr = List[Scalar[W]](length=2 * slots, fill=unum[W, 0.0]())
    var work = List[Scalar[W]](length=2 * slots, fill=unum[W, 0.0]())
    var x: List[Scalar[W]] = [_word[W](0.5)]
    var g = List[Scalar[W]](length=1, fill=unum[W, 0.0]())
    var one: List[Scalar[W]] = [_word[W](1.0)]
    var got = um_value_grad[W](_at[W](plan), _at[W](scr), _at[W](x), _at[W](g))
    _near(name + "(1/2)", _number[W](got), value, tol)
    _near("the slope of " + name + " at 1/2, back", _number[W](g[0]), slope, tol)
    um_hessian_product[W](_at[W](plan), _at[W](scr), _at[W](work), _at[W](one), _at[W](g))
    _near("the second derivative of " + name + " at 1/2", _number[W](g[0]), curve, tol)
    um_jacobian_column[W](_at[W](plan), _at[W](scr), _at[W](work), 0, _at[W](g))
    _near("the slope of " + name + " at 1/2, forward", _number[W](g[0]), slope, tol)
    _ = len(plan)  # read and written through their pointers above
    _ = len(scr)
    _ = len(work)
    _ = len(x)
    _ = len(one)


def _functions[W: DType](tol: Float64) raises:
    """y(1/2), y' and y'': log(3/2), 2/3, -4/9; sqrt(e) - 1, sqrt(e), sqrt(e); arctan(1/2), 4/5, -16/25; pi/6, 2/sqrt(3), 1/2 (4/3)^(3/2);
    tan(1/2) = t, 1 + t^2, 2 t (1 + t^2)."""
    _function[W](OPS_LOG1P, "log1p", 0.4054651081081644, 0.6666666666666666, -0.4444444444444444, tol)
    _function[W](OPS_EXPM1, "expm1", 0.6487212707001282, 1.6487212707001282, 1.6487212707001282, tol)
    _function[W](OPS_ARCTAN, "arctan", 0.4636476090008061, 0.8, -0.64, tol)
    _function[W](OPS_ARCSIN, "arcsin", 0.5235987755982989, 1.1547005383792515, 0.7698003589195010, tol)
    _function[W](OPS_TAN, "tan", 0.5463024898437905, 1.2984464104095248, 1.4186890138709113, tol)


def _compared[W: DType](kind: Int, a: Scalar[W], b: Scalar[W]) raises -> Float64:
    """Two inputs of one number, their comparison."""
    var xi: List[Int64] = [1, 2, 1, 1, 1, 1, 0, 1, 69, 2, 0, 1, 1, Int64(kind), 0, 1, 2, 1, 1]
    var plan = _plan[W](xi, "a comparison")
    var scr = List[Scalar[W]](length=2 * _slots(xi), fill=unum[W, 0.0]())
    var x: List[Scalar[W]] = [a, b]
    var got = _number[W](um_value[W](_at[W](plan), _at[W](scr), _at[W](x)))
    _ = len(plan)
    _ = len(scr)
    _ = len(x)
    return got


def _comparisons[W: DType]() raises:
    """a == b, a > b, a < b, a >= b, a <= b, a != b at (1, 2), (2, 2), (3, 2) and (NaN, 2)."""
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    var firsts: List[Float64] = [1.0, 2.0, 3.0, nan]
    var wanted: List[Float64] = [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
    for kind in range(6):  # small-loop(the comparisons)
        for k in range(4):  # small-loop(the pairs)
            var got = _compared[W](kind, _word[W](firsts[k]), _word[W](2.0))
            require(got == wanted[4 * kind + k], "comparison " + String(kind) + " of pair " + String(k) + ": " + String(got))


def _choice[W: DType]() raises:
    """where(c, a, b) of three inputs of one number, c (1, 0, a NaN or 2^-149), and its gradient: to what is taken 1, to the rest 0."""
    var xi: List[Int64] = [1, 3, 1, 1, 1, 1, 1, 1, 0, 1, 68, 3, 0, 1, 2, 0, 0, 1, 3, 1, 1]
    var plan = _plan[W](xi, "a choice")
    var scr = List[Scalar[W]](length=2 * _slots(xi), fill=unum[W, 0.0]())
    var inf = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    # (the last condition, 2^-149, is given by its bits below: it is below the normal float32 numbers, and no 0)
    var conditions: List[Float64] = [1.0, 0.0, nan, 1.0, 0.0]
    var firsts: List[Float64] = [3.0, inf, 3.0, -0.0, 3.0]
    firsts[3] = bitcast[DType.float64](UInt64(1) << UInt64(63))  # (-0 by its bits)
    var seconds: List[Float64] = [nan, 5.0, 5.0, 7.0, 5.0]
    var wanted: List[Float64] = [3.0, 5.0, 3.0, 0.0, 3.0]
    for k in range(5):  # small-loop(the cases)
        var x: List[Scalar[W]] = [_word[W](conditions[k]), _word[W](firsts[k]), _word[W](seconds[k])]
        if k == 4:
            comptime if W == DType.uint64:
                x[0] = rebind[Scalar[W]](UInt64(874) << UInt64(52))
            else:
                x[0] = rebind[Scalar[W]](bitcast[DType.float32](UInt32(1)))
        var g = List[Scalar[W]](length=3, fill=unum[W, 0.0]())
        var got = um_value_grad[W](_at[W](plan), _at[W](scr), _at[W](x), _at[W](g))
        require(_number[W](got) == wanted[k], "choice " + String(k) + ": " + String(_number[W](got)))
        var first = 1.0 if k != 1 else 0.0
        require(_number[W](g[0]) == 0.0 and _number[W](g[1]) == first and _number[W](g[2]) == 1.0 - first, "choice " + String(k) + ": its gradient")
        if k == 3:  # (the sign of the zero that is taken stays)
            require(bitcast[DType.uint64](_number[W](got)) == UInt64(1) << UInt64(63), "a choice of -0 keeps its sign")
        _ = len(x)
    _ = len(plan)
    _ = len(scr)


def _edges[W: DType]() raises:
    """Where the five functions end, and the sign of their zeros: what core/elementary_words.mojo states of both words."""
    var inf = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    var below = bitcast[DType.float64](UInt64(1) << UInt64(63))
    for kind in range(EW_COUNT):  # small-loop(the five)
        var at_zero = _number[W](uelementary[W](kind, _word[W](below)))
        require(bitcast[DType.uint64](at_zero) == UInt64(1) << UInt64(63), "function " + String(kind) + " of -0 is -0")
    _near("arctan(inf)", _number[W](uelementary[W](EW_ARCTAN, _word[W](inf))), 1.5707963267948966, 2e-7)
    _near("arctan(-1)", _number[W](uelementary[W](EW_ARCTAN, _word[W](-1.0))), -0.7853981633974483, 2e-7)
    _near("arcsin(-1)", _number[W](uelementary[W](EW_ARCSIN, _word[W](-1.0))), -1.5707963267948966, 2e-7)
    require(_number[W](uelementary[W](EW_EXPM1, _word[W](-inf))) == -1.0, "expm1(-inf) is -1")
    require(_number[W](uelementary[W](EW_EXPM1, _word[W](inf))) == inf, "expm1(inf) is infinite")
    var past = _number[W](uelementary[W](EW_ARCSIN, _word[W](1.5)))
    require(past != past, "arcsin(3/2) is no number")


def run_elementary_checks() raises:
    _edges[DType.float32]()
    _edges[DType.uint64]()
    _functions[DType.float32](3e-6)
    _functions[DType.uint64](1e-12)
    _comparisons[DType.float32]()
    _comparisons[DType.uint64]()
    _choice[DType.float32]()
    _choice[DType.uint64]()
    # (a float32 below the normal ones is 0 to a comparison, as it is to the arithmetic; in float64 it is the number it is)
    var tiny = bitcast[DType.float32](UInt32(1))
    require(_compared[DType.float32](0, tiny, Float32(0.0)) == 1.0, "a float32 below the normal ones equals 0")
    var wide = UInt64(874) << UInt64(52)  # (2^-149, the same number)
    require(_compared[DType.uint64](0, wide, dw(0.0)) == 0.0, "the same number in float64 does not")
    print("usermodel elementary: all checks passed")
