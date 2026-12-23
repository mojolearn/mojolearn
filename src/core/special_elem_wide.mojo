# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF THE TABLE'S WIDE KERNELS (lane w766, 2026-12-23): the kernels of `mojolearn.special.elementwise.v1` that
take a fourth operand or the element's own index, or answer more than two results (core/special_elem_eval.mojo `sx_is_wide`).
They have an element step of their own so that `sx_element`, and the launch around it, stay as they are for every other
kernel. Element i is called alike by the host loop and the device kernel of core/special_elem_entry.mojo.

AN INDEXED KERNEL (`sx_is_indexed`) has parameters in place of operand arrays, each one word for the whole call (put in the
plan by the entry's `_admit_rule`), and element i is member i of what they define: node i of a Gauss rule and its weight.
No state, no allocation, no launch."""
from core.cast_in import f64_to_f32_bits
from core.d64_words import D64, D64_ZERO, dcanon, dto_int
from core.special_elem_eval import (
    sx_results, SX_ELLIPJ, SX_ELLIPRJ, SX_EVAL_JACOBI, SX_EVAL_SH_JACOBI, SX_HYP2F1, SX_ROOTS_CHEBYT, SX_ROOTS_GENLAGUERRE,
    SX_ROOTS_HERMITE, SX_ROOTS_JACOBI,
)
from core.special_ellip_d64 import sx_ellipj, sx_rj
from core.special_hyper_d64 import sx_hyp2f1
from core.special_orth_d64 import (
    sx_eval_jacobi, sx_eval_sh_jacobi, sx_nodes_chebyshev, sx_nodes_hermite, sx_nodes_jacobi, sx_nodes_laguerre,
)
from core.special_tails_eval import TailsP, TP_OUT_F32, _operand

comptime Wide = SIMD[DType.uint64, 4]


@always_inline
def _single(x: D64) -> Wide:
    return Wide(x, D64_ZERO, D64_ZERO, D64_ZERO)


@always_inline
def _double(x: SIMD[DType.uint64, 2]) -> Wide:
    return Wide(x[0], x[1], D64_ZERO, D64_ZERO)


@always_inline
def sx_eval_wide[OP: Int](a: D64, b: D64, c: D64, d: D64, i: Int) -> Wide:
    """Kernel OP at the operands a, b, c, d (those it takes) and, for an indexed one, the element's index: its results."""
    comptime if OP == SX_ELLIPJ:
        return sx_ellipj(a, b)
    elif OP == SX_ELLIPRJ:
        return _single(sx_rj(a, b, c, d))
    elif OP == SX_EVAL_JACOBI:
        return _single(sx_eval_jacobi(a, b, c, d))
    elif OP == SX_EVAL_SH_JACOBI:
        return _single(sx_eval_sh_jacobi(a, b, c, d))
    elif OP == SX_HYP2F1:
        return _single(sx_hyp2f1(a, b, c, d))
    elif OP == SX_ROOTS_JACOBI:
        return _double(sx_nodes_jacobi(dto_int(a), i, b, c, d))
    elif OP == SX_ROOTS_GENLAGUERRE:
        return _double(sx_nodes_laguerre(dto_int(a), i, b, c))
    elif OP == SX_ROOTS_HERMITE:
        return _double(sx_nodes_hermite(dto_int(a), i, b, c))
    else:
        comptime assert OP == SX_ROOTS_CHEBYT, "core/special_elem_wide.mojo: unknown operation"
        return _double(sx_nodes_chebyshev(dto_int(a), i, b))


@always_inline
def _put(value: D64, single: Bool, dst: TailsP, i: Int):
    """The canonical word of a result, or its float32 rounding."""
    if single:
        dst.bitcast[UInt32]()[i] = f64_to_f32_bits(dcanon(value))
    else:
        dst[i] = dcanon(value)


@always_inline
def sx_element_wide[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                             d2: TailsP, d3: TailsP):
    """Element i of the wide kernel OP: read the operands, evaluate, write each result to its array (d1 .. d3: those
    `sx_results` counts; no kernel writes another)."""
    var r = sx_eval_wide[OP](
        _operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2), _operand(plan, 3, i, o3), i)
    var single = Int(plan[TP_OUT_F32]) != 0
    _put(r[0], single, d0, i)
    comptime if sx_results(OP) >= 2:
        _put(r[1], single, d1, i)
    comptime if sx_results(OP) == 4:
        _put(r[2], single, d2, i)
        _put(r[3], single, d3, i)
