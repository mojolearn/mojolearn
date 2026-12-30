# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERANDS OF AN ELEMENTWISE CALL OVER core/tails_plan.mojo's PLAN (out of core/special_tails_entry.mojo unchanged, lane
w1119, 2026-12-30): NumPy's broadcast of their shapes with its refusal, and the plan words of one operand. The entry of the special
functions (core/special_elem_entry.mojo), the entries of the distributions and those of the samples' statistics write their plans
with these. While they stood in the distributions' entry, which reads the laws' codes and compiles their bodies, every added law
rebuilt the special functions. Imports no law.

CARE: once per operand per call; the loops are over operands and axes. State: none. Unsafe memory operations: none."""
from core.fn_f5_shared import f5_count
from core.member_dtypes import MEMBER_F32
from core.same_ints import same_ints
from core.tails_plan import (
    TP_OPS, TP_OP_WORDS, TP_MODE, TP_DTYPE, TP_COUNT, TP_STRIDES, TM_ONE, TM_SAME, TM_BROADCAST, TD_F64, TD_F32,
)


def _np_shape(shape: List[Int]) -> String:
    """NumPy's spelling of a shape in its broadcast refusals: () (3,) (3,1)."""
    var text = String("(")
    for k in range(len(shape)):  # small-loop(an array's axes, at most eight)
        if k > 0:
            text += ","
        text += String(shape[k])
    if len(shape) == 1:
        text += ","
    return text + ")"


def _broadcast(shapes: List[List[Int]]) raises -> List[Int]:
    """NumPy's broadcast shape of the operands (aligned on the right, each axis equal or 1), or its refusal."""
    var rank = 0
    for k in range(len(shapes)):  # small-loop(the operands, at most five)
        rank = max(rank, len(shapes[k]))
    var out = List[Int](length=rank, fill=1)
    for k in range(len(shapes)):  # small-loop(the operands)
        var s = shapes[k].copy()
        var off = rank - len(s)
        for d in range(len(s)):  # small-loop(an operand's axes)
            var e = s[d]
            if e == 1:
                continue
            if out[off + d] == 1:
                out[off + d] = e
            elif out[off + d] != e:
                var text = String("ValueError: operands could not be broadcast together with shapes")
                for j in range(len(shapes)):  # small-loop(the operands)
                    text += " " + _np_shape(shapes[j])
                raise Error(text + " ")
    return out^


def _put_operand(mut plan: List[UInt64], k: Int, shape: List[Int], dtype: Int, result_shape: List[Int]):
    """Operand k's plan words (the module note of core/special_tails_eval.mojo): its mode, dtype, count and the
    element strides of its broadcast against the result's shape (0 on an axis it does not have or has as 1)."""
    _put_operand_at(plan, TP_OPS + k * TP_OP_WORDS, shape, dtype, result_shape)


def _put_operand_at(mut plan: List[UInt64], base: Int, shape: List[Int], dtype: Int, result_shape: List[Int]):
    """`_put_operand` at the operand's first plan word."""
    var count = f5_count(shape)
    plan[base + TP_DTYPE] = UInt64(TD_F32 if dtype == MEMBER_F32 else TD_F64)
    plan[base + TP_COUNT] = UInt64(count)
    if count == 1:
        plan[base + TP_MODE] = UInt64(TM_ONE)
        return
    if same_ints(shape, result_shape):
        plan[base + TP_MODE] = UInt64(TM_SAME)
        return
    plan[base + TP_MODE] = UInt64(TM_BROADCAST)
    var rank = len(result_shape)
    var off = rank - len(shape)
    var stride = 1
    for back in range(len(shape)):  # small-loop(an operand's axes, last first: its row-major strides)
        var d = len(shape) - 1 - back
        plan[base + TP_STRIDES + off + d] = UInt64(0 if shape[d] == 1 else stride)
        stride *= shape[d]
