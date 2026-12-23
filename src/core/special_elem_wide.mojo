# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF THE TABLE'S WIDE KERNELS (lane w766, 2026-12-23): the kernels of `mojolearn.special.elementwise.v1` that
take a fourth operand or the element's own index, answer more than two results or complex ones from real operands, or
stack theirs along leading axes (core/special_elem_eval.mojo `sx_is_wide`). They have an element step of their own so that
`sx_element`, and the launch around it, stay as they are for every other kernel. Element i is called alike by the host loop
and the device kernel of core/special_elem_entry.mojo.

AN INDEXED KERNEL (`sx_is_indexed`) has parameters in place of operand arrays, each one word for the whole call (put in the
plan by the entry's `_admit_rule` and `_admit_sequence`), and element i is member i of what they define: node i of a Gauss
rule and its weight, zero i of a function, number i.

A STACKED KERNEL (`sx_is_stacked`) answers a result of shape (derivatives, [degrees, orders,] *the operands' broadcast
shape): the plan's word TP_C0 is the broadcast shape's element count, TP_C1 the degrees and TP_FLAG the orders of an `_all`
function (0 degrees: the degree and the order are operands 0 and 1), TP_SEED assoc_legendre_p's norm. The orders stand as
SciPy stores them, 0 .. m and then -m .. -1. Each element is evaluated by itself, from its own degree and order: an
`_all` call pays the recurrence of every degree it answers.
No state, no allocation, no launch."""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_TWO, dcanon, deq, dfrom_int, dto_int
from core.special_bessel_more_d64 import (
    sx_airy, sx_airy_zero, sx_bessel_zero, sx_hankel, sx_hankel_diff, sx_y_zero_pair, BZ_J, BZ_JP, BZ_Y, BZ_YP,
)
from core.special_dist_d64 import sx_bdtr, sx_bernoulli, sx_euler, sx_lambertw, sx_nbdtr
from core.special_elem_eval import (
    sx_is_complex, sx_is_stacked, sx_results, SX_AI_ZEROS, SX_AIRY, SX_ASSOC_LEGENDRE_P, SX_BDTR, SX_BERNOULLI, SX_C64,
    SX_C128, SX_ELLIPJ, SX_ELLIPRJ, SX_EVAL_JACOBI, SX_EVAL_SH_JACOBI, SX_H1VP, SX_HANKEL1, SX_HYP2F1, SX_JN_ZEROS,
    SX_JNYN_ZEROS, SX_LAMBERTW, SX_NBDTR, SX_ROOTS_CHEBYT, SX_ROOTS_GENLAGUERRE, SX_ROOTS_HERMITE, SX_ROOTS_JACOBI,
    SX_SPH_HARM_Y, SX_SPH_LEGENDRE_P, SX_Y0_ZEROS,
)
from core.special_ellip_d64 import sx_ellipj, sx_rj
from core.special_hyper_d64 import sx_hyp2f1
from core.special_legendre_d64 import sx_assoc_legendre, sx_sph_harm, sx_sph_legendre
from core.special_orth_d64 import (
    sx_eval_jacobi, sx_eval_sh_jacobi, sx_nodes_chebyshev, sx_nodes_hermite, sx_nodes_jacobi, sx_nodes_laguerre,
)
from core.special_tails_eval import (
    TailsP, TP_C0, TP_C1, TP_DTYPE, TP_FLAG, TP_MODE, TP_OPS, TP_OUT_F32, TP_SEED, _operand, _operand_offset,
)

comptime Wide = SIMD[DType.uint64, 4]


@always_inline
def _single(x: D64) -> Wide:
    return Wide(x, D64_ZERO, D64_ZERO, D64_ZERO)


@always_inline
def _double(x: SIMD[DType.uint64, 2]) -> Wide:
    return Wide(x[0], x[1], D64_ZERO, D64_ZERO)


@always_inline
def _zero_of(which: D64, n: D64, i: Int) -> D64:
    """Zero i of J_n (which 0), J_n' (1), Y_n (2) or Y_n' (3)."""
    if deq(which, D64_ZERO):
        return sx_bessel_zero[BZ_J](n, i)
    if deq(which, D64_ONE):
        return sx_bessel_zero[BZ_JP](n, i)
    if deq(which, D64_TWO):
        return sx_bessel_zero[BZ_Y](n, i)
    return sx_bessel_zero[BZ_YP](n, i)


@always_inline
def sx_eval_wide[OP: Int](a: D64, b: D64, c: D64, d: D64, i: Int) -> Wide:
    """Kernel OP at the operands a, b, c, d (those it takes) and, for an indexed one, the element's index: its results, a
    complex one as two words."""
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
    elif OP == SX_HANKEL1:
        var form = dto_int(c)
        return _double(sx_hankel(a, b, form >= 2, (form & 1) != 0))
    elif OP == SX_H1VP:
        return _double(sx_hankel_diff(a, b, c, not deq(d, D64_ZERO)))
    elif OP == SX_AIRY:
        return sx_airy(a, b)
    elif OP == SX_BDTR:
        return _single(sx_bdtr(a, b, c, d))
    elif OP == SX_NBDTR:
        return _single(sx_nbdtr(a, b, c, d))
    elif OP == SX_JN_ZEROS:
        return _single(_zero_of(b, a, i))
    elif OP == SX_JNYN_ZEROS:
        return Wide(sx_bessel_zero[BZ_J](a, i), sx_bessel_zero[BZ_JP](a, i), sx_bessel_zero[BZ_Y](a, i),
                    sx_bessel_zero[BZ_YP](a, i))
    elif OP == SX_Y0_ZEROS:
        var pair = sx_y_zero_pair(dto_int(a), i)
        return Wide(pair[0], D64_ZERO, pair[1], D64_ZERO)
    elif OP == SX_AI_ZEROS:
        return sx_airy_zero(i, a)
    elif OP == SX_BERNOULLI:
        return _single(sx_bernoulli(i) if deq(a, D64_ZERO) else sx_euler(i))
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
def _put_pair(re: D64, im: D64, single: Bool, dst: TailsP, i: Int):
    """The two words of complex element i."""
    _put(re, single, dst, 2 * i)
    _put(im, single, dst, 2 * i + 1)


@always_inline
def _complex_operand(plan: TailsP, i: Int, src: TailsP) -> SIMD[DType.uint64, 2]:
    """Operand 0 for element i, complex or real as lent."""
    comptime base = TP_OPS
    var kind = Int(plan[base + TP_DTYPE])
    if kind != SX_C64 and kind != SX_C128:
        return SIMD[DType.uint64, 2](_operand(plan, 0, i, src), D64_ZERO)
    var off = _operand_offset(plan, base, Int(plan[base + TP_MODE]), i)
    if kind == SX_C64:
        var pair = src.bitcast[UInt32]()
        return SIMD[DType.uint64, 2](
            f32_to_f64_bits(UInt64(pair[2 * off])), f32_to_f64_bits(UInt64(pair[2 * off + 1])))
    return SIMD[DType.uint64, 2](src[2 * off], src[2 * off + 1])


@always_inline
def _element_stacked[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, dst: TailsP):
    """Element i of a stacked kernel (module note)."""
    var inner = Int(plan[TP_C0])
    var lead = i // inner
    var j = i % inner
    var degrees = Int(plan[TP_C1])
    var n: D64
    var m: D64
    if degrees > 0:
        var orders = Int(plan[TP_FLAG])
        var cell = lead % (degrees * orders)
        lead = lead // (degrees * orders)
        var q = cell % orders
        n = dfrom_int(cell // orders)
        m = dfrom_int(q if q <= orders // 2 else q - orders)
    else:
        n = _operand(plan, 0, j, o0)
        m = _operand(plan, 1, j, o1)
    var z = _operand(plan, 2, j, o2)
    var last = _operand(plan, 3, j, o3)
    var single = Int(plan[TP_OUT_F32]) != 0
    comptime if OP == SX_ASSOC_LEGENDRE_P:
        _put(sx_assoc_legendre(n, m, z, last, Int(plan[TP_SEED]) != 0, lead), single, dst, i)
    elif OP == SX_SPH_LEGENDRE_P:
        _put(sx_sph_legendre(n, m, z, lead), single, dst, i)
    else:
        comptime assert OP == SX_SPH_HARM_Y, "core/special_elem_wide.mojo: unknown stacked operation"
        var y = sx_sph_harm(n, m, z, last)
        _put_pair(y[0], y[1], single, dst, i)


@always_inline
def sx_element_wide[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                             d2: TailsP, d3: TailsP):
    """Element i of the wide kernel OP: read the operands, evaluate, write each result to its array (d1 .. d3: those
    `sx_results` counts; no kernel writes another)."""
    comptime if sx_is_stacked(OP):
        _element_stacked[OP](plan, i, o0, o1, o2, o3, d0)
    elif OP == SX_LAMBERTW:
        var z = _complex_operand(plan, i, o0)
        var w = sx_lambertw(z[0], z[1], _operand(plan, 1, i, o1), _operand(plan, 2, i, o2))
        _put_pair(w[0], w[1], Int(plan[TP_OUT_F32]) != 0, d0, i)
    else:
        var r = sx_eval_wide[OP](
            _operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2), _operand(plan, 3, i, o3), i)
        var single = Int(plan[TP_OUT_F32]) != 0
        comptime if sx_is_complex(OP):
            _put_pair(r[0], r[1], single, d0, i)
            comptime if sx_results(OP) == 2:
                _put_pair(r[2], r[3], single, d1, i)
        else:
            _put(r[0], single, d0, i)
            comptime if sx_results(OP) >= 2:
                _put(r[1], single, d1, i)
            comptime if sx_results(OP) == 4:
                _put(r[2], single, d2, i)
                _put(r[3], single, d3, i)
