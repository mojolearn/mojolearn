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
function (0 degrees: the degree and the order are operands 0 and 1), TP_SEED twice the highest derivative plus
assoc_legendre_p's norm. The orders stand as SciPy stores them, 0 .. m and then -m .. -1. Its unit is one order at one
element of the broadcast arguments: the recurrence passes through every degree once and each is written as it is reached,
with all its derivatives, so an `_all` call costs a step a value. A harmonic's gradient and Hessian are results of their own
(d1 of two, d3 of four entries a value).
No state, no allocation, no launch."""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ZERO, D64_ONE, D64_TWO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dgt, disnan,
    dle, dlt, dmul, dneg, dsub, dto_int,
)
from core.special_bessel_more_d64 import (
    sx_airy, sx_airy_zero, sx_bessel_zero, sx_hankel, sx_hankel_diff, sx_y_zero_pair, BZ_J, BZ_JP, BZ_Y, BZ_YP,
)
from core.special_cylinder_d64 import sx_pbdv, sx_pbvv, sx_pbwa, sx_stirling2
from core.special_kelvin_d64 import sx_bessel_integrals, sx_besselpoly, sx_kelvin_parts, sx_struve_integrals
from core.special_dist_d64 import sx_bdtr, sx_bernoulli, sx_euler, sx_lambertw, sx_nbdtr
from core.special_elem_eval import (
    sx_element, sx_is_complex, sx_is_stacked, sx_is_wide, sx_results, SX_AI_ZEROS, SX_AIRY, SX_ASSOC_LEGENDRE_P, SX_BDTR,
    SX_BER, SX_BERNOULLI, SX_BESSELPOLY, SX_C64, SX_C128, SX_ELLIPJ, SX_ELLIPRJ, SX_EVAL_JACOBI, SX_EVAL_SH_JACOBI,
    SX_H1VP, SX_HANKEL1, SX_HYP2F1, SX_ITJ0Y0, SX_ITSTRUVE0, SX_JN_ZEROS, SX_JNYN_ZEROS, SX_KELVIN, SX_LAMBERTW, SX_LQN,
    SX_MATHIEU_A, SX_MATHIEU_CEM, SX_NBDTR, SX_OBL_ANG1, SX_OBL_RAD1, SX_PBDV, SX_PBVV, SX_PBWA, SX_PRO_ANG1, SX_PRO_CV,
    SX_PRO_RAD1, SX_ROOTS_CHEBYT, SX_ROOTS_GENLAGUERRE, SX_ROOTS_HERMITE, SX_ROOTS_JACOBI, SX_SPH_HARM_Y,
    SX_SPH_LEGENDRE_P, SX_STIRLING2, SX_Y0_ZEROS, SX_ZERO_AT, SX_ZEROS_MERGE,
)
from core.special_ellip_d64 import sx_ellipj, sx_rj
from core.special_hyper_d64 import sx_hyp2f1
from core.special_elem_d64 import sx_sincos
from core.special_legendre_d64 import (
    assoc_bend, assoc_scale, assoc_scale_step, assoc_slope, half_power, second_first, second_ratio, second_slope,
    second_spread, sphere_bend, sphere_slope, sphere_start, sphere_step, sphere_value,
)
from core.special_orth_d64 import (
    sx_eval_jacobi, sx_eval_sh_jacobi, sx_nodes_chebyshev, sx_nodes_hermite, sx_nodes_jacobi, sx_nodes_laguerre,
)
from core.special_poly_d64 import (
    PX_GEGENBAUER_START, px_gegenbauer_is_middle, px_gegenbauer_step, px_gegenbauer_value, px_grown, px_is_degree,
)
from core.special_tails_eval import (
    TailsP, TP_C0, TP_C1, TP_DTYPE, TP_FLAG, TP_MODE, TP_N, TP_OPS, TP_OUT_F32, TP_SEED, _operand, _operand_offset,
)
from core.special_wave_d64 import (
    sx_mathieu, sx_mathieu_value, sx_spheroidal_angle, sx_spheroidal_radial, sx_spheroidal_value,
)
from core.z64_words import Z64, z_of

comptime Wide = SIMD[DType.uint64, 4]
comptime _THREE = UInt64(0x4008000000000000)
#: 2^600 and 2^-512
comptime _PAST = UInt64(0x6570000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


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
    elif OP == SX_ZERO_AT:
        return _single(_zero_of(b, a, dto_int(c)))
    elif OP == SX_BER:
        var which = dto_int(b)
        var falls = (which & 2) != 0
        var p = sx_kelvin_parts(a, not falls, falls)
        # (the bits of `which` by turns: no lane of a vector is chosen at run time)
        var even = p[4] if which >= 4 else p[0]
        var odd = p[5] if which >= 4 else p[1]
        if falls:
            even = p[6] if which >= 4 else p[2]
            odd = p[7] if which >= 4 else p[3]
        return _single(odd if (which & 1) != 0 else even)
    elif OP == SX_ITJ0Y0:
        return _double(sx_bessel_integrals(a, dto_int(b)))
    elif OP == SX_ITSTRUVE0:
        return _single(sx_struve_integrals(a, dto_int(b)))
    elif OP == SX_BESSELPOLY:
        return _single(sx_besselpoly(a, b, c))
    elif OP == SX_STIRLING2:
        return _single(sx_stirling2(a, b))
    elif OP == SX_MATHIEU_A:
        return _single(sx_mathieu_value(a, b, c))
    elif OP == SX_MATHIEU_CEM:
        return _double(sx_mathieu(a, b, c, d))
    elif OP == SX_PRO_CV:
        return _single(sx_spheroidal_value(a, b, c, not deq(d, D64_ZERO)))
    elif OP == SX_PRO_ANG1 or OP == SX_OBL_ANG1:
        return _double(sx_spheroidal_angle(a, b, c, d, OP == SX_OBL_ANG1))
    elif OP == SX_PRO_RAD1 or OP == SX_OBL_RAD1:
        return _double(sx_spheroidal_radial(a, b, c, d, OP == SX_OBL_RAD1))
    elif OP == SX_PBDV:
        return _double(sx_pbdv(a, b))
    elif OP == SX_PBVV:
        return _double(sx_pbvv(a, b))
    elif OP == SX_PBWA:
        return _double(sx_pbwa(a, b))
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
def _put_sphere[OP: Int](n: Int, m: Int, reach: Int, v: Array[UInt64, 5], wave: Z64, single: Bool, at: Int, step: Int,
                         d0: TailsP, d1: TailsP, d3: TailsP):
    """The answers of degree n and order m from the orthonormal functions of the orders m - 2 .. m + 2 (`v`, those within
    `reach`): the value and its derivatives in the angle at `at`, `at + step`, ..; of a harmonic, times exp(i m phi) = `wave`,
    the value, its gradient (theta, phi) in `d1` and its Hessian, row by row, in `d3`."""
    var value = v[2]
    var slope = sphere_slope(n, m, v[1], v[3]) if reach > 0 else D64_ZERO
    var bend = sphere_bend(n, m, v[0], value, v[4]) if reach > 1 else D64_ZERO
    comptime if OP == SX_SPH_LEGENDRE_P:
        _put(value, single, d0, at)
        if reach > 0:
            _put(slope, single, d0, at + step)
        if reach > 1:
            _put(bend, single, d0, at + 2 * step)
    else:
        var order = dfrom_int(m)
        _put_pair(dmul(value, wave[0]), dmul(value, wave[1]), single, d0, at)
        if reach > 0:  # d / d phi multiplies by i m
            var turned = dmul(order, value)
            _put_pair(dmul(slope, wave[0]), dmul(slope, wave[1]), single, d1, 2 * at)
            _put_pair(dneg(dmul(turned, wave[1])), dmul(turned, wave[0]), single, d1, 2 * at + 1)
        if reach > 1:
            var cross = dmul(order, slope)
            var last = dneg(dmul(dmul(order, order), value))
            _put_pair(dmul(bend, wave[0]), dmul(bend, wave[1]), single, d3, 4 * at)
            for k in range(1, 3):  # small-loop(the two equal entries beside the diagonal)
                _put_pair(dneg(dmul(cross, wave[1])), dmul(cross, wave[0]), single, d3, 4 * at + k)
            _put_pair(dmul(last, wave[0]), dmul(last, wave[1]), single, d3, 4 * at + 3)


@always_inline
def _walk_sphere[OP: Int](first: Int, last: Int, m: Int, reach: Int, theta: D64, phi: D64, single: Bool, at: Int, row: Int,
                          step: Int, d0: TailsP, d1: TailsP, d3: TailsP):
    """The degrees first .. last of order m at one angle, degree n written at `at + (n - first) row`: one pass of the
    recurrence of each order the derivatives need."""
    var turn = sx_sincos(theta)
    var wave = z_of(D64_ZERO)
    comptime if OP == SX_SPH_HARM_Y:
        var around = sx_sincos(dmul(dfrom_int(m), phi))
        wave = Z64(around[1], around[0])
    var states = Array[UInt64, 20](fill=D64_ZERO)
    var least = max(abs(m) - reach, 0)
    for n in range(min(least, first), last + 1):  # small-loop(the degrees of one scalar: at most 10^6)
        var v = Array[UInt64, 5](fill=D64_ZERO)
        for t in range(2 - reach, 3 + reach):  # small-loop(the orders beside m: at most five)
            var own = m + t - 2
            var size = abs(own)
            if n < size:
                continue
            var state: SIMD[DType.uint64, 4]
            if n == size:
                state = sphere_start(size, turn[0])
            else:
                state = sphere_step(SIMD[DType.uint64, 4](
                    states[4 * t], states[4 * t + 1], states[4 * t + 2], states[4 * t + 3]), n, size, turn[1])
            for k in range(4):  # small-loop(the state's words)
                states[4 * t + k] = state[k]
            v[t] = sphere_value(state, own)
        if n >= first:
            _put_sphere[OP](n, m, reach, v, wave, single, at + (n - first) * row, step, d0, d1, d3)


@always_inline
def _walk_assoc(first: Int, last: Int, signed_m: Int, reach: Int, z: D64, outside: Bool, normalized: Bool, single: Bool,
                at: Int, row: Int, step: Int, d0: TailsP):
    """`_walk_sphere` of P_n^m(z) and its first `reach` derivatives in z: on the cut |z| < 1's factor (-1)^m (1 - z^2)^(m/2),
    or `outside` (z^2 - 1)^(m/2)."""
    var m = abs(signed_m)
    var s = dmul(dsub(z, D64_ONE), dadd(z, D64_ONE))
    if not outside:
        s = dneg(s)
    # order m has (-1)^m on the first branch; order -m has it only once more
    var negative = (m & 1) != 0 and signed_m >= 0 and not outside
    var half_slope = z if outside else dneg(z)  # s' / 2
    var power = half_power(s, m)
    var power2 = half_power(s, m - 2) if reach > 0 and m > 0 else D64_ZERO
    var power4 = half_power(s, m - 4) if reach > 1 and m > 0 else D64_ZERO
    # C_(n - m)^(m + 1/2) and its derivatives, 2 a C_(n - m - 1)^(a + 1) and 4 a (a + 1) C_(n - m - 2)^(a + 2)
    var factor1 = dfrom_int(2 * m + 1)  # 2 a
    var twice1 = dfrom_int(2 * m + 3)
    var twice2 = dfrom_int(2 * m + 5)
    var factor2 = dmul(factor1, twice1)
    var a0 = dadd(dfrom_int(m), D64_HALF)
    var a1 = dadd(a0, D64_ONE)
    var a2 = dadd(a0, D64_TWO)
    var c0 = PX_GEGENBAUER_START
    var c1 = PX_GEGENBAUER_START
    var c2 = PX_GEGENBAUER_START
    var middle = px_gegenbauer_is_middle(a0, z)  # (the three parameters are above -1/2: one answer)
    var scale = D64_ONE
    for n in range(min(m, first), last + 1):  # small-loop(the degrees of one scalar: at most 10^6)
        var value = D64_ZERO
        var slope = D64_ZERO
        var bend = D64_ZERO
        if n >= m:
            var k = n - m
            if k > 0:
                c0 = px_gegenbauer_step(c0, k, a0, factor1, z, middle)
            if reach > 0 and k > 1:
                c1 = px_gegenbauer_step(c1, k - 1, a1, twice1, z, middle)
            if reach > 1 and k > 2:
                c2 = px_gegenbauer_step(c2, k - 2, a2, twice2, z, middle)
            if n == max(m, first):
                scale = _signed(assoc_scale(n, m, signed_m < 0, normalized), negative)
            elif n > first:
                scale = assoc_scale_step(scale, n, m, signed_m < 0, normalized)
            if n >= first:
                var own = px_gegenbauer_value(c0, k, z, middle)
                value = dmul(scale, dmul(power, own))
                if reach > 0:
                    var one = dmul(factor1, px_gegenbauer_value(c1, k - 1, z, middle)) if k > 0 else D64_ZERO
                    slope = dmul(scale, assoc_slope(m, half_slope, power, power2, own, one))
                    if reach > 1:
                        var two = dmul(factor2, px_gegenbauer_value(c2, k - 2, z, middle)) if k > 1 else D64_ZERO
                        bend = dmul(scale, assoc_bend(m, z, half_slope, power, power2, power4, own, one, two, outside))
        if n >= first:
            var here = at + (n - first) * row
            _put(value, single, d0, here)
            if reach > 0:
                _put(slope, single, d0, here + step)
            if reach > 1:
                _put(bend, single, d0, here + 2 * step)


@always_inline
def _element_stacked[OP: Int](plan: TailsP, u: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                              d3: TailsP):
    """Unit u of a stacked kernel (module note): one order at one element of the broadcast arguments, every degree and every
    derivative of it."""
    var inner = Int(plan[TP_C0])
    var j = u % inner
    var degrees = Int(plan[TP_C1])
    var orders = Int(plan[TP_FLAG])
    var word = Int(plan[TP_SEED])
    var reach = word >> 1
    var single = Int(plan[TP_OUT_F32]) != 0
    var z = _operand(plan, 2, j, o2)
    var other = _operand(plan, 3, j, o3)
    var row = orders * inner
    var step = max(degrees, 1) * row
    var first = 0
    var last = degrees - 1
    var m = u // inner
    var served = not disnan(z)
    if degrees > 0:
        if m > orders // 2:
            m -= orders
    else:
        var n_word = _operand(plan, 0, j, o0)
        var m_word = _operand(plan, 1, j, o1)
        served = served and px_is_degree(n_word) and px_is_degree(m_word) and not dlt(n_word, D64_ZERO)
        if served:
            first = dto_int(n_word)
            m = dto_int(m_word)
        last = first
    comptime if OP == SX_ASSOC_LEGENDRE_P:
        # the branch 2 or 3 (SciPy's words); NaN for another
        var outside = deq(other, _THREE)
        served = served and (outside or deq(other, D64_TWO))
        if served:
            _walk_assoc(first, last, m, reach, z, outside, (word & 1) != 0, single, u, row, step, d0)
    else:
        comptime assert OP == SX_SPH_LEGENDRE_P or OP == SX_SPH_HARM_Y, "core/special_elem_wide.mojo: unknown stacked operation"
        if served:
            _walk_sphere[OP](first, last, m, reach, z, other, single, u, row, step, d0, d1, d3)
    if served:
        return
    for n in range(last - first + 1):  # small-loop(the degrees of one scalar)
        var at = u + n * row
        comptime if OP == SX_SPH_HARM_Y:
            _put_pair(D64_NAN, D64_NAN, single, d0, at)
            for k in range(2 if reach > 0 else 0):  # small-loop(the gradient's entries)
                _put_pair(D64_NAN, D64_NAN, single, d1, 2 * at + k)
            for k in range(4 if reach > 1 else 0):  # small-loop(the Hessian's)
                _put_pair(D64_NAN, D64_NAN, single, d3, 4 * at + k)
        else:
            for k in range(reach + 1):  # small-loop(the value and its derivatives)
                _put(D64_NAN, single, d0, at + k * step)


@always_inline
def _element_second(plan: TailsP, j: Int, o2: TailsP, d0: TailsP, d1: TailsP):
    """Unit j of lqn: Q_n and Q_n' of every degree at element j of the argument, degree n written at n times the argument's
    count further. Upward where the degrees are too few for the recurrence's other solution to grow by more than e (all of
    them on the cut); else the ratios are walked down twice, first for the size of the lowest, then to write each."""
    var z = _operand(plan, 2, j, o2)
    var inner = Int(plan[TP_C0])
    var degrees = Int(plan[TP_C1])
    var single = Int(plan[TP_OUT_F32]) != 0
    var x = dabs(z)
    var turned = dlt(z, D64_ZERO)  # Q_n(-x) = -(-1)^n Q_n(x)
    if disnan(z) or x == D64_INF or deq(x, D64_ONE):
        for n in range(degrees):  # small-loop(the degrees of one scalar)
            var value = D64_NAN if disnan(z) else (D64_ZERO if x == D64_INF else D64_INF)
            var steep = value if x == D64_INF or disnan(z) else D64_INF
            _put(_signed(value, turned and (n & 1) == 0), single, d0, n * inner + j)
            _put(_signed(steep, turned and (n & 1) != 0), single, d1, n * inner + j)
        return
    var first = second_first(x)
    var spread = second_spread(x) if dgt(x, D64_ONE) else D64_ZERO
    if dle(dmul(spread, dfrom_int(degrees)), D64_ONE):
        var before = D64_ZERO
        var here = first
        for n in range(degrees):  # small-loop(the degrees of one scalar: at most 10^6)
            if n == 1:
                before = here
                here = dsub(dmul(x, first), D64_ONE)
            elif n > 1:
                var top = dsub(dmul(dmul(dfrom_int(2 * n - 1), x), here), dmul(dfrom_int(n - 1), before))
                before = here
                here = ddiv(top, dfrom_int(n))
            _put(_signed(here, turned and (n & 1) == 0), single, d0, n * inner + j)
            _put(_signed(second_slope(n, x, here, before), turned and (n & 1) != 0), single, d1, n * inner + j)
        return
    # the ratio of a degree this much higher is forgotten to exp(-40)
    var top = degrees + dto_int(ddiv(dfrom_int(20), spread)) + 2
    var size = D64_ONE  # Q_0 over Q of the highest degree, 2^(512 t) taken out
    var taken = 0
    for pass_ in range(2):  # small-loop(the two walks)
        var ratio = D64_ZERO
        var here = D64_ONE
        var lifted = 0
        var scale = ddiv(first, size)
        for n in range(top, 0, -1):  # small-loop(the degrees of one scalar and those above: at most some 2 10^7)
            ratio = second_ratio(n, x, ratio)
            if n >= degrees:
                continue
            # `here` is Q_n over Q of the highest degree
            var before = ddiv(here, ratio)
            if pass_ == 1:
                var value = px_grown(dmul(here, scale), lifted - taken)
                _put(_signed(value, turned and (n & 1) == 0), single, d0, n * inner + j)
                _put(_signed(second_slope(n, x, value, ddiv(value, ratio)), turned and (n & 1) != 0), single, d1,
                     n * inner + j)
            here = before
            if dgt(here, _PAST):
                here = dmul(here, _DOWN)
                lifted += 1
        size = here
        taken = lifted
    _put(_signed(first, turned), single, d0, j)
    _put(second_slope(0, x, first, D64_ZERO), single, d1, j)


@always_inline
def _element_merge(plan: TailsP, c: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                   d2: TailsP, d3: TailsP):
    """Unit c of a merge: candidate c's place among the plan's TP_N values of `o0`, the earlier of two equal ones first; where
    it is below TP_C0 the value goes there, and its three whole numbers of `o1`, `o2` and `o3` beside it."""
    var mine = o0[c]
    var place = 0
    for j in range(Int(plan[TP_N])):  # small-loop(the candidates: at most some 2600)
        if dlt(o0[j], mine) or (j < c and deq(o0[j], mine)):
            place += 1
    if place < Int(plan[TP_C0]):
        d0[place] = mine
        d1[place] = o1[c]
        d2[place] = o2[c]
        d3[place] = o3[c]


@always_inline
def sx_element_any[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                            d2: TailsP, d3: TailsP):
    """Element (or unit) i of a kernel of a group (`sx_group`), of either element step."""
    comptime if sx_is_wide(OP):
        sx_element_wide[OP](plan, i, o0, o1, o2, o3, d0, d1, d2, d3)
    else:
        sx_element[OP](plan, i, o0, o1, o2, d0, d1)


@always_inline
def sx_element_wide[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                             d2: TailsP, d3: TailsP):
    """Element i of the wide kernel OP: read the operands, evaluate, write each result to its array (d1 .. d3: those
    `sx_results` counts; no kernel writes another, but a stacked one: its note)."""
    comptime if OP == SX_LQN:
        _element_second(plan, i, o2, d0, d1)
    elif OP == SX_ZEROS_MERGE:
        _element_merge(plan, i, o0, o1, o2, o3, d0, d1, d2, d3)
    elif OP == SX_KELVIN:
        var parts = sx_kelvin_parts(_operand(plan, 0, i, o0), True, True)
        var single = Int(plan[TP_OUT_F32]) != 0
        _put_pair(parts[0], parts[1], single, d0, i)
        _put_pair(parts[2], parts[3], single, d1, i)
        _put_pair(parts[4], parts[5], single, d2, i)
        _put_pair(parts[6], parts[7], single, d3, i)
    elif sx_is_stacked(OP):
        _element_stacked[OP](plan, i, o0, o1, o2, o3, d0, d1, d3)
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
