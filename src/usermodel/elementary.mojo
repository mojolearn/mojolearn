# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEVEN MORE PRIMITIVES OF THE SAVED PROGRAMS' EVALUATOR (lane w1474, 2027-01-02; docs/plans/PROGRAMS_AS_DATA.md section 5): a comparison, a choice,
log(1 + x), exp(x) - 1, arctan, arcsin and tan, over either word (usermodel/arith.mojo). usermodel/eval.mojo's cells call these functions behind
their own operations, so every family that evaluates a program has them, by one body.

THE VALUES of the five functions, and their derivatives, are core/elementary_words.mojo's: the library's own bodies of them, so a kernel that
becomes a program keeps its words. The comparisons are core/width_words.mojo's, and the choice tests what a Session's `where` tests.

  a < b, a <= b, a == b, a != b   1 or 0, of the operands as the arithmetic reads them (a float32 below the normal ones is 0); a NaN is equal to
                                  nothing, so only != holds of one. a > b is b < a, and a >= b is b <= a (usermodel/lower.mojo)
  where(c, a, b)                  pick(c, a) + skip(c, b): each is its operand where c chooses it and else -0, and x + -0 is x for every x, -0
                                  and the infinities included. What is not chosen never reaches the sum, whatever it is. c chooses a where any bit
                                  of it but the sign is set (autograd/import_ops.mojo `_cond`): a NaN does, and so does a number below the
                                  normal ones, as in NumPy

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
from std.memory import bitcast
from core.elementary_words import (
    EW_ARCSIN, EW_ARCTAN, EW_CODE, EW_EXPM1, EW_LOG1P, EW_TAN, uelementary, uelementary_curve, uelementary_slope,
)
from core.width_words import ueq, uflush, ule, ult, uneg, unum
from usermodel.words import UO_EQ, UO_LE, UO_LOG1P, UO_LT, UO_PICK

#: the record's codes of the five functions (usermodel/lower.mojo THE LANGUAGE), which a program written by the library holds
#: (composed/text.mojo, equations/expr.mojo) and a Session replays (autograd/special_session.mojo)
comptime OPS_LOG1P = EW_CODE + EW_LOG1P
comptime OPS_EXPM1 = EW_CODE + EW_EXPM1
comptime OPS_ARCTAN = EW_CODE + EW_ARCTAN
comptime OPS_ARCSIN = EW_CODE + EW_ARCSIN
comptime OPS_TAN = EW_CODE + EW_TAN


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
    """Whether the condition c hands UO_PICK (UO_SKIP) its other operand: read by its bits, which no column flushes."""
    var held: Bool
    comptime if W == DType.uint64:
        held = (rebind[UInt64](c) & UInt64(0x7FFFFFFFFFFFFFFF)) != UInt64(0)
    else:
        held = (bitcast[DType.uint32](rebind[Float32](c)) & UInt32(0x7FFFFFFF)) != UInt32(0)
    return held == (op == UO_PICK)


@always_inline
def more_unary[W: DType](op: Int, x: Scalar[W]) -> Scalar[W]:
    """UO_LOG1P .. UO_TAN of one element."""
    return uelementary(op - UO_LOG1P, x)


@always_inline
def more_slope[W: DType](op: Int, x: Scalar[W], y: Scalar[W]) -> Scalar[W]:
    """dy / dx (the module note's table)."""
    return uelementary_slope(op - UO_LOG1P, x, y)


@always_inline
def more_curve[W: DType](op: Int, x: Scalar[W], y: Scalar[W]) -> Scalar[W]:
    """d2y / dx2 (the module note's table)."""
    return uelementary_curve(op - UO_LOG1P, x, y)
