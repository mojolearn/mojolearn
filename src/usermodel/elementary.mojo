# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEVEN MORE PRIMITIVES OF THE SAVED PROGRAMS' EVALUATOR (lane w1474, 2027-01-02; docs/plans/PROGRAMS_AS_DATA.md section 5): a comparison, a choice,
log(1 + x), exp(x) - 1, arctan, arcsin and tan, over either word (usermodel/arith.mojo). usermodel/eval.mojo's cells call these functions behind
their own operations, so every family that evaluates a program has them, by one body.

THE VALUES: core/width_words.mojo's comparisons and `ulog1p`, core/elementary_words.mojo's functions: in float64 the cells of the library's own
kernels for these functions, so a kernel that becomes a program keeps its words.

  a < b, a <= b, a == b, a != b   1 or 0, of the operands as the arithmetic reads them (a float32 below the normal ones is 0); a NaN is equal to
                                  nothing, so only != holds of one. a > b is b < a, and a >= b is b <= a (usermodel/lower.mojo)
  where(c, a, b)                  pick(c, a) + skip(c, b): each is its operand where c chooses it and else -0, and x + -0 is x for every x, -0
                                  and the infinities included. What is not chosen never reaches the sum, whatever it is

THE DERIVATIVES (y the result, dy its adjoint), as usermodel/eval.mojo's table:
    log1p     dx += dy (1 / (1 + x))                 expm1    dx += dy (y + 1)
    arctan    dx += dy (1 / (1 + x x))               arcsin   dx += dy (1 / sqrt((1 - x) (1 + x)))
    tan       dx += dy (1 + y y)
    pick      db += dy where c is not 0              skip     db += dy where c is 0; nothing to c, nor to what is compared
and the second ones, for the Hessian's products:
    log1p     -s s, s = 1 / (1 + x)                  expm1    y + 1
    arctan    -2 x s s, s = 1 / (1 + x x)            arcsin   x s (s s), s the slope
    tan       2 y (1 + y y)

Inlined functions of values: no launch, no allocation, no state."""
from core.elementary_words import uasin, uatan, uexpm1, utan
from core.width_words import ueq, uflush, ule, ulog1p, ult, uneg, unum
from usermodel.arith import uadd, udiv, umul, usqrt, usub
from usermodel.words import UO_ARCSIN, UO_ARCTAN, UO_EQ, UO_EXPM1, UO_LE, UO_LOG1P, UO_LT, UO_NE, UO_PICK, UO_TAN

#: the record's codes of the five functions (usermodel/lower.mojo THE LANGUAGE), which a program written by the library holds
#: (composed/text.mojo, equations/expr.mojo). A Session has no kernel of its own for them (autograd/program.mojo PROGRAM_MAX_CODE lies below), so
#: it refuses to load a program that holds one
comptime OPS_LOG1P = 320
comptime OPS_EXPM1 = 321
comptime OPS_ARCTAN = 322
comptime OPS_ARCSIN = 323
comptime OPS_TAN = 324


@always_inline
def more_binary[W: DType](op: Int, a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """UO_LT .. UO_SKIP of one element."""
    if op < UO_PICK:
        var x = uflush(a)
        var y = uflush(b)
        var holds: Bool
        if op == UO_LT:
            holds = ult(x, y)
        elif op == UO_LE:
            holds = ule(x, y)
        else:
            holds = ueq(x, y) == (op == UO_EQ)
        return unum[W, 1.0]() if holds else unum[W, 0.0]()
    # (the sign of a 0 turned, not a literal -0.0: a literal's arithmetic has one zero)
    return b if more_chosen(op, a) else uneg(unum[W, 0.0]())


@always_inline
def more_chosen[W: DType](op: Int, c: Scalar[W]) -> Bool:
    """Whether the condition c hands UO_PICK (UO_SKIP) its other operand."""
    return ueq(uflush(c), unum[W, 0.0]()) != (op == UO_PICK)


@always_inline
def more_unary[W: DType](op: Int, x: Scalar[W]) -> Scalar[W]:
    """UO_LOG1P .. UO_TAN of one element."""
    if op == UO_LOG1P:
        return ulog1p(x)
    if op == UO_EXPM1:
        return uexpm1(x)
    if op == UO_ARCTAN:
        return uatan(x)
    if op == UO_ARCSIN:
        return uasin(x)
    return utan(x)


@always_inline
def more_slope[W: DType](op: Int, x: Scalar[W], y: Scalar[W]) -> Scalar[W]:
    """dy / dx (the module note's table)."""
    var one = unum[W, 1.0]()
    if op == UO_EXPM1:
        return uadd(y, one)
    if op == UO_TAN:
        return uadd(one, umul(y, y))
    if op == UO_LOG1P:
        return udiv(one, uadd(one, x))
    if op == UO_ARCTAN:
        return udiv(one, uadd(one, umul(x, x)))
    return udiv(one, usqrt(umul(usub(one, x), uadd(one, x))))


@always_inline
def more_curve[W: DType](op: Int, x: Scalar[W], y: Scalar[W]) -> Scalar[W]:
    """d2y / dx2 (the module note's table)."""
    var s = more_slope(op, x, y)
    if op == UO_EXPM1:
        return s
    if op == UO_TAN:
        return umul(umul(unum[W, 2.0](), y), s)
    var square = umul(s, s)
    if op == UO_LOG1P:
        return uneg(square)
    if op == UO_ARCTAN:
        return umul(umul(unum[W, -2.0](), x), square)
    return umul(x, umul(s, square))
