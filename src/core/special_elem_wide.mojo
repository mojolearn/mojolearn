# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF THE TABLE'S WIDE KERNELS (lane w766, 2026-12-23): the kernels of `mojolearn.special.elementwise.v1` that
take a fourth operand or the element's own index, answer more than two results or complex ones from real operands, or
stack theirs along leading axes (core/special_elem_eval.mojo `sx_is_wide`). They have an element step of their own so that
`sx_element`, and the launch around it, stay as they are for every other kernel. Element i is called alike by the host loop
and the device kernel of core/special_group_run.mojo.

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

A KERNEL OF A COMPLEX ARGUMENT (`sx_is_z`, lane w792) runs `sx_element_z`; one that reads a fifth operand (`sx_is_five`: a
characteristic value given beside its four others) or the word in that place `sx_eval_five`.
No state, no allocation, no launch."""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ZERO, D64_ONE, D64_TWO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dgt, disnan,
    dle, dlt, dmul, dneg, dsub, dto_int,
)
from core.contin_d64 import CONT_NCF, CONT_NCT, CONT_NCX2
from core.special_bessel_more_d64 import (
    sx_airy, sx_airy_zero, sx_bessel_zero, sx_hankel, sx_hankel_diff, sx_spherical, sx_y_zero_pair, BD_J, BD_Y, BZ_J, BZ_JP,
    BZ_Y, BZ_YP,
)
from core.special_bessel_z64 import z_airy, z_bessel, z_bessel_diff, z_spherical, z_y_zero
from core.special_cylinder_d64 import sx_pbdv, sx_pbvv, sx_pbwa, sx_stirling2
from core.special_elem_z64 import (
    z_digamma, z_erf, z_erf_zero, z_erfc, z_exp1, z_expi, z_expm1, z_factorialk, z_fresnel, z_fresnel_zero, z_gamma, z_log1p,
    z_log_ndtr,
    z_loggamma, z_modfresnel, z_ndtr, z_rc, z_rd, z_rf, z_rg, z_rgamma, z_rj, z_shichi, z_sici, z_spence, z_wrightomega, z_xlogy,
    z_zeta,
)
from core.special_hyper_z64 import z_hyp0f1, z_orthogonal
from core.special_inverse_d64 import (
    sx_dirichlet, sx_gamma_scale, sx_noncentral, sx_normal_parameter, sx_parameter, sx_tukey_lambda, sx_wright_bessel,
)
from core.special_kelvin_d64 import (
    sx_airy_integrals, sx_bessel_integrals, sx_besselpoly, sx_kelvin_parts, sx_kelvin_zero, sx_struve_integrals,
)
from core.special_dist_d64 import sx_bdtr, sx_bernoulli, sx_euler, sx_lambertw, sx_nbdtr
from core.special_elem_eval import (
    sx_element, sx_is_complex, sx_is_stacked, sx_is_wide, sx_results, SX_AI_ZEROS, SX_AIRY, SX_ASSOC_LEGENDRE_P, SX_BDTR,
    SX_BER, SX_BERNOULLI, SX_BESSELPOLY, SX_C64, SX_C128, SX_ELLIPJ, SX_ELLIPRJ, SX_EVAL_JACOBI, SX_EVAL_SH_JACOBI,
    SX_H1VP, SX_HANKEL1, SX_HYP2F1, SX_ITJ0Y0, SX_ITSTRUVE0, SX_JN_ZEROS, SX_JNYN_ZEROS, SX_KELVIN, SX_LAMBERTW, SX_LQN,
    SX_MATHIEU_A, SX_MATHIEU_CEM, SX_NBDTR, SX_OBL_ANG1, SX_OBL_RAD1, SX_PBDV, SX_PBVV, SX_PBWA, SX_PRO_ANG1, SX_PRO_CV,
    SX_PRO_RAD1, SX_ROOTS_CHEBYT, SX_ROOTS_GENLAGUERRE, SX_ROOTS_HERMITE, SX_ROOTS_JACOBI, SX_SPH_HARM_Y,
    SX_SPH_LEGENDRE_P, SX_STIRLING2, SX_Y0_ZEROS, SX_ZERO_AT, SX_ZEROS_MERGE,
    sx_is_five, sx_is_z, SX_ASSOC_LEGENDRE_Z, SX_ELLIP_HARM, SX_ELLIP_HARM_2, SX_ELLIP_NORMAL, SX_FACTORIALK_Z, SX_LQMN,
    SX_LQMN_Z,
    SX_PBDN_SEQ, SX_AIRY_Z, SX_BDTRIK, SX_BER_ZEROS, SX_BESSEL_DIFF_Z, SX_BESSEL_Z, SX_CHNDTR, SX_DIGAMMA_Z, SX_DIRIC,
    SX_ELLIPRC_Z, SX_ELLIPRD_Z, SX_ELLIPRF_Z, SX_ELLIPRG_Z, SX_ELLIPRJ_Z, SX_Y_ZEROS_Z, SX_ERF_Z, SX_ERF_ZEROS, SX_ERFC_Z,
    SX_EXP1_Z, SX_EXPI_Z,
    SX_EXPM1_Z, SX_FRESNEL_Z, SX_FRESNEL_ZEROS, SX_GAMMA_Z, SX_GDTRIA, SX_HYP0F1_Z, SX_HYPER_Z, SX_ITAIRY, SX_LMBDA,
    SX_LOG1P_Z, SX_LOG_NDTR_Z, SX_LOGGAMMA_Z, SX_MATHIEU_EVEN_COEF, SX_MATHIEU_MODCEM1, SX_MODFRESNELP, SX_NCFDTR, SX_NCTDTR,
    SX_NDTR_Z, SX_NRDTRIMN, SX_OBL_ANG1_CV, SX_OBL_RAD1_CV, SX_OBL_RAD2, SX_OBL_RAD2_CV, SX_PBDV_SEQ, SX_PRO_ANG1_CV,
    SX_PRO_CV_SEQ, SX_PRO_RAD1_CV, SX_PRO_RAD2, SX_PRO_RAD2_CV, SX_RGAMMA_Z, SX_RICCATI_JN, SX_ROOTS_CHEBYC,
    SX_ROOTS_SH_LEGENDRE, SX_SHICHI_Z, SX_SICI_Z, SX_SPENCE_Z, SX_SPHERICAL_Z, SX_TKLMBDA, SX_WRIGHT_BESSEL,
    SX_WRIGHTOMEGA_Z, SX_XLOG1PY_Z, SX_XLOGY_Z, SX_ZETA_Z, SX_EVAL_SLOPE,
)
from core.special_ellip_d64 import sx_ellipj, sx_rj
from core.special_ellipsoidal_d64 import sx_ellip_harm, sx_ellip_harm_2, sx_ellip_normal
from core.special_hyper_d64 import sx_hyp0f1, sx_hyp2f1
from core.special_elem_d64 import sx_sincos
from core.special_legendre_d64 import (
    assoc_bend, assoc_scale, assoc_scale_step, assoc_slope, half_power, second_first, second_ratio, second_slope,
    second_spread, sphere_bend, sphere_slope, sphere_start, sphere_step, sphere_value,
)
from core.special_orth_d64 import sx_eval_jacobi, sx_eval_sh_jacobi
from core.special_orth_rule import (
    orth_rule_node, ORTH_NODE_CHEBYSHEV, ORTH_NODE_CHEBYSHEV_ON, ORTH_NODE_HERMITE, ORTH_NODE_JACOBI, ORTH_NODE_JACOBI_ON,
    ORTH_NODE_LAGUERRE,
)
from core.special_orth_slope_d64 import sx_orth_slope
from core.special_poly_d64 import (
    PX_GEGENBAUER_START, px_gegenbauer_is_middle, px_gegenbauer_step, px_gegenbauer_value, px_grown, px_is_degree,
)
from core.tails_plan import (
    TP_C0, TP_C1, TP_DTYPE, TP_FLAG, TP_MODE, TP_N, TP_OPS, TP_OP_WORDS, TP_OUT_F32, TP_SEED, _operand, _operand_offset,
)
from core.words_up import TailsP
from core.special_wave_d64 import (
    sx_mathieu, sx_mathieu_coefficient, sx_mathieu_modified, sx_mathieu_value, sx_spheroidal_angle, sx_spheroidal_radial,
    sx_spheroidal_second, sx_spheroidal_value,
)
from core.z64_words import Z64, z_add, z_div, z_exp, z_log, z_mul, z_of, z_size, z_spread, z_sqrt, z_sub, z_times

comptime Wide = SIMD[DType.uint64, 4]
comptime _THREE = UInt64(0x4008000000000000)
comptime _QUARTER = UInt64(0x3FD0000000000000)
#: 2^600, 2^-600, 2^512 and 2^-512
comptime _PAST = UInt64(0x6570000000000000)
comptime _UNDER = UInt64(0x1A70000000000000)
comptime _UP = UInt64(0x5FF0000000000000)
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
def _of_place(place: Int, x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The operand that stands where the unknown would: the argument's (0), a parameter's (1 .. 3); the argument for the function
    itself (-1), which reads no probability."""
    if place == 1:
        return s1
    if place == 2:
        return s2
    return s3 if place == 3 else x


@always_inline
def sx_eval_five[OP: Int](a: D64, b: D64, c: D64, d: D64, e: D64) -> Wide:
    """Kernel OP of `sx_is_five` at its operands: (m, n, c, cv, x), or a noncentral F's (dfn, dfd, nc, f) and its number e."""
    comptime if OP == SX_NCFDTR:
        var place = dto_int(e) - 1
        return _single(sx_noncentral[CONT_NCF](place, d, a, b, c, _of_place(place, d, a, b, c)))
    elif OP == SX_EVAL_SLOPE:
        return _single(sx_orth_slope(a, b, c, d, dto_int(e)))
    elif OP == SX_ELLIP_HARM_2:
        return _single(sx_ellip_harm_2(a, b, c, d, e))
    elif OP == SX_PRO_ANG1_CV or OP == SX_OBL_ANG1_CV:
        return _double(sx_spheroidal_angle[True](a, b, c, d, e, OP == SX_OBL_ANG1_CV))
    elif OP == SX_PRO_RAD1_CV or OP == SX_OBL_RAD1_CV:
        return _double(sx_spheroidal_radial[True](a, b, c, d, e, OP == SX_OBL_RAD1_CV))
    else:
        comptime assert OP == SX_PRO_RAD2_CV or OP == SX_OBL_RAD2_CV, "core/special_elem_wide.mojo: unknown operation"
        return _double(sx_spheroidal_second[True](a, b, c, d, e, OP == SX_OBL_RAD2_CV))


@always_inline
def sx_eval_z[OP: Int](a: Z64, b: Z64, c: Z64) -> Wide:
    """Kernel OP of a complex argument (`sx_is_z`, but those of several functions) at its operands: its one result or its two."""
    comptime if OP == SX_ERF_Z:
        return _double(z_erf(a))
    elif OP == SX_ERFC_Z:
        return _double(z_erfc(a))
    elif OP == SX_NDTR_Z:
        return _double(z_ndtr(a))
    elif OP == SX_LOG_NDTR_Z:
        return _double(z_log_ndtr(a))
    elif OP == SX_DIGAMMA_Z:
        return _double(z_digamma(a))
    elif OP == SX_LOG1P_Z:
        return _double(z_log1p(a))
    elif OP == SX_EXPM1_Z:
        return _double(z_expm1(a))
    elif OP == SX_XLOGY_Z or OP == SX_XLOG1PY_Z:
        return _double(z_xlogy(a, b, OP == SX_XLOG1PY_Z))
    elif OP == SX_ZETA_Z:
        return _double(z_zeta(a))
    elif OP == SX_FACTORIALK_Z:
        return _double(z_factorialk(a, b))
    elif OP == SX_GAMMA_Z:
        return _double(z_gamma(a))
    elif OP == SX_LOGGAMMA_Z:
        return _double(z_loggamma(a))
    elif OP == SX_RGAMMA_Z:
        return _double(z_rgamma(a))
    elif OP == SX_FRESNEL_Z:
        return z_fresnel(a)
    elif OP == SX_EXP1_Z:  # (exp1 is expn of order 1: its argument is operand 1)
        return _double(z_exp1(b))
    elif OP == SX_EXPI_Z:
        return _double(z_expi(a))
    elif OP == SX_SHICHI_Z:
        return z_shichi(a)
    elif OP == SX_SICI_Z:
        return z_sici(a)
    elif OP == SX_SPENCE_Z:
        return _double(z_spence(a))
    elif OP == SX_WRIGHTOMEGA_Z:
        return _double(z_wrightomega(a))
    elif OP == SX_ELLIPRC_Z:
        return _double(z_rc(a, b))
    elif OP == SX_ELLIPRD_Z:
        return _double(z_rd(a, b, c))
    elif OP == SX_ELLIPRF_Z:
        return _double(z_rf(a, b, c))
    else:
        comptime assert OP == SX_ELLIPRG_Z, "core/special_elem_wide.mojo: unknown operation"
        return _double(z_rg(a, b, c))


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
    elif OP == SX_Y_ZEROS_Z:
        return z_y_zero(dto_int(a), i)
    elif OP == SX_AI_ZEROS:
        return sx_airy_zero(i, a)
    elif OP == SX_BERNOULLI:
        return _single(sx_bernoulli(i) if deq(a, D64_ZERO) else sx_euler(i))
    elif OP == SX_ROOTS_JACOBI:
        return _double(orth_rule_node[ORTH_NODE_JACOBI](dto_int(a), i, b, c, d))
    elif OP == SX_ROOTS_GENLAGUERRE:
        return _double(orth_rule_node[ORTH_NODE_LAGUERRE](dto_int(a), i, b, c, d))
    elif OP == SX_ROOTS_HERMITE:
        return _double(orth_rule_node[ORTH_NODE_HERMITE](dto_int(a), i, b, c, d))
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
        return _double(sx_spheroidal_angle[False](a, b, c, D64_ZERO, d, OP == SX_OBL_ANG1))
    elif OP == SX_PRO_RAD1 or OP == SX_OBL_RAD1:
        return _double(sx_spheroidal_radial[False](a, b, c, D64_ZERO, d, OP == SX_OBL_RAD1))
    elif OP == SX_PRO_RAD2 or OP == SX_OBL_RAD2:
        return _double(sx_spheroidal_second[False](a, b, c, D64_ZERO, d, OP == SX_OBL_RAD2))
    elif OP == SX_MATHIEU_MODCEM1:
        var which = dto_int(d)
        return _double(sx_mathieu_modified(a, b, c, (which & 1) != 0, which >= 2))
    elif OP == SX_PRO_CV_SEQ:
        return _single(sx_spheroidal_value(a, dadd(a, dfrom_int(i)), b, not deq(c, D64_ZERO)))
    elif OP == SX_MATHIEU_EVEN_COEF:
        return _single(sx_mathieu_coefficient(a, b, c, i))
    elif OP == SX_MODFRESNELP:
        return z_modfresnel(a, not deq(d, D64_ZERO))
    elif OP == SX_ITAIRY:
        return sx_airy_integrals(a)
    elif OP == SX_BER_ZEROS:
        return _single(sx_kelvin_zero(dto_int(a), i))
    elif OP == SX_ERF_ZEROS:
        return _double(z_erf_zero(i) if deq(a, D64_ZERO) else z_fresnel_zero(i, deq(a, D64_TWO)))
    elif OP == SX_FRESNEL_ZEROS:
        var s = z_fresnel_zero(i, True)
        var c_zero = z_fresnel_zero(i, False)
        return Wide(s[0], s[1], c_zero[0], c_zero[1])
    elif OP == SX_ROOTS_CHEBYC:
        return _double(orth_rule_node[ORTH_NODE_CHEBYSHEV_ON](dto_int(a), i, b, c, d))
    elif OP == SX_ROOTS_SH_LEGENDRE:
        return _double(orth_rule_node[ORTH_NODE_JACOBI_ON](dto_int(a), i, b, c, d))
    elif OP == SX_DIRIC:
        return _single(sx_dirichlet(a, b))
    elif OP == SX_TKLMBDA:
        return _single(sx_tukey_lambda(a, b))
    elif OP == SX_LMBDA:
        # Lambda_v = 0F1(; v + 1; -x^2 / 4), its derivative -x / (2 (v + 1)) 0F1(; v + 2; -x^2 / 4)
        var under = dadd(dadd(a, dfrom_int(i)), D64_ONE)
        var at = dneg(dmul(D64_HALF, dmul(D64_HALF, dmul(b, b))))
        var slope = dmul(dneg(ddiv(dmul(D64_HALF, b), under)), sx_hyp0f1(dadd(under, D64_ONE), at))
        return Wide(sx_hyp0f1(under, at), slope, D64_ZERO, D64_ZERO)
    elif OP == SX_RICCATI_JN:  # x j_i(x), or x y_i(x) (b), and the derivative
        var order = dfrom_int(i)
        var here: D64
        var slope: D64
        if deq(b, D64_ZERO):
            here = sx_spherical[BD_J](order, a, D64_ZERO)
            slope = sx_spherical[BD_J](order, a, D64_ONE)
        else:
            here = sx_spherical[BD_Y](order, a, D64_ZERO)
            slope = sx_spherical[BD_Y](order, a, D64_ONE)
        return Wide(dmul(a, here), dadd(here, dmul(a, slope)), D64_ZERO, D64_ZERO)
    elif OP == SX_PBDV_SEQ:
        var order = dadd(a, dfrom_int(i))
        return _double(sx_pbdv(order, b) if deq(c, D64_ZERO) else sx_pbvv(order, b))
    elif OP == SX_PBDN_SEQ:  # D_i(z), z = a + i b: D_k+1 = z D_k - k D_k-1 from exp(-z^2 / 4), D_k' = z D_k / 2 - D_k+1
        var z = Z64(a, b)
        var here = z_exp(z_times(z_mul(z, z), dneg(_QUARTER)))
        var before = z_of(D64_ZERO)
        for k in range(i):  # small-loop(the orders of one scalar)
            var next = z_sub(z_mul(z, here), z_times(before, dfrom_int(k)))
            before = here
            here = next
        var next = z_sub(z_mul(z, here), z_times(before, dfrom_int(i)))
        var slope = z_sub(z_times(z_mul(z, here), D64_HALF), next)
        return Wide(here[0], here[1], slope[0], slope[1])
    elif OP == SX_ELLIP_NORMAL:
        return _single(sx_ellip_normal(a, b, c, d))
    elif OP == SX_BDTRIK:
        return _single(sx_parameter(dto_int(d), a, b, c))
    elif OP == SX_CHNDTR:  # (x, df, nc), and p in the place of the unknown
        var place = dto_int(d) - 1
        return _single(sx_noncentral[CONT_NCX2](place, a, b, c, D64_ZERO, _of_place(place, a, b, c, D64_ZERO)))
    elif OP == SX_NCTDTR:  # (df, nc, t)
        var place = dto_int(d) - 1
        return _single(sx_noncentral[CONT_NCT](place, c, a, b, D64_ZERO, _of_place(place, c, a, b, D64_ZERO)))
    elif OP == SX_NRDTRIMN:
        return _single(sx_normal_parameter(dto_int(d), a, b, c))
    elif OP == SX_GDTRIA:
        return _single(sx_gamma_scale(a, b, c, deq(d, D64_ZERO)))
    elif OP == SX_WRIGHT_BESSEL:
        return _single(sx_wright_bessel(a, b, c, d))
    elif OP == SX_PBDV:
        return _double(sx_pbdv(a, b))
    elif OP == SX_PBVV:
        return _double(sx_pbvv(a, b))
    elif OP == SX_PBWA:
        return _double(sx_pbwa(a, b))
    else:
        comptime assert OP == SX_ROOTS_CHEBYT, "core/special_elem_wide.mojo: unknown operation"
        return _double(orth_rule_node[ORTH_NODE_CHEBYSHEV](dto_int(a), i, b, c, d))


@always_inline
def _put(value: D64, single: Bool, dst: TailsP, i: Int):
    """The canonical word of a result, or its float32 rounding."""
    if single:
        dst.unsafe_bitcast[UInt32]()[unsafe_offset=i] = f64_to_f32_bits(dcanon(value))
    else:
        dst[unsafe_offset=i] = dcanon(value)


@always_inline
def _put_pair(re: D64, im: D64, single: Bool, dst: TailsP, i: Int):
    """The two words of complex element i."""
    _put(re, single, dst, 2 * i)
    _put(im, single, dst, 2 * i + 1)


@always_inline
def _complex_operand(plan: TailsP, k: Int, i: Int, src: TailsP) -> SIMD[DType.uint64, 2]:
    """Operand k for element i, complex or real as lent."""
    var base = TP_OPS + k * TP_OP_WORDS
    var kind = Int(plan[unsafe_offset=base + TP_DTYPE])
    if kind != SX_C64 and kind != SX_C128:
        return SIMD[DType.uint64, 2](_operand(plan, k, i, src), D64_ZERO)
    var off = _operand_offset(plan, base, Int(plan[unsafe_offset=base + TP_MODE]), i)
    if kind == SX_C64:
        var pair = src.unsafe_bitcast[UInt32]()
        return SIMD[DType.uint64, 2](
            f32_to_f64_bits(UInt64(pair[unsafe_offset=2 * off])), f32_to_f64_bits(UInt64(pair[unsafe_offset=2 * off + 1])))
    return SIMD[DType.uint64, 2](src[unsafe_offset=2 * off], src[unsafe_offset=2 * off + 1])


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
            comptime for k in range(4):  # (the state's words: each lane a compile-time one, lane w952)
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


def _root_power(root: Z64, q: Int) -> Z64:
    """root^q of a whole q, by its binary digits."""
    var r = z_of(D64_ONE)
    var base = root
    var rest = abs(q)
    while rest > 0:  # small-loop(the digits of q: at most twenty)
        if (rest & 1) != 0:
            r = z_mul(r, base)
        base = z_mul(base, base)
        rest >>= 1
    return z_div(z_of(D64_ONE), r) if q < 0 else r


@always_inline
def _gegenbauer_step(here: Z64, before: Z64, k: Int, a: D64, z: Z64) -> Z64:
    """C_k^(a)(z) from those of k - 1 and k - 2, k >= 1 (DLMF 18.9.1)."""
    var top = z_times(z_mul(z, here), dmul(D64_TWO, dadd(dfrom_int(k - 1), a)))
    var back = z_times(before, dadd(dfrom_int(k - 2), dmul(D64_TWO, a)))
    return z_times(z_sub(top, back), ddiv(D64_ONE, dfrom_int(k)))


@always_inline
def _walk_assoc_z(first: Int, last: Int, signed_m: Int, reach: Int, z: Z64, outside: Bool, normalized: Bool, single: Bool,
                  at: Int, row: Int, step: Int, d0: TailsP):
    """`_walk_assoc` of a complex z: the root of 1 - z^2 is sqrt(1 - z) sqrt(1 + z), or that of z^2 - 1 `outside` sqrt(z - 1)
    sqrt(z + 1), each principal, so the cuts are |z| > 1, or z < 1, on the real axis, their side named by the sign of a zero
    imaginary part. z is not +-1."""
    var m = abs(signed_m)
    var above = Z64(dsub(D64_ONE, z[0]), dneg(z[1]))
    if outside:
        above = Z64(dsub(z[0], D64_ONE), z[1])
    var root = z_mul(z_sqrt(above), z_sqrt(Z64(dadd(z[0], D64_ONE), z[1])))
    var negative = (m & 1) != 0 and signed_m >= 0 and not outside
    var half_slope = z if outside else z_times(z, dneg(D64_ONE))
    var power = _root_power(root, m)
    var power2 = _root_power(root, m - 2) if reach > 0 and m > 0 else z_of(D64_ZERO)
    var power4 = _root_power(root, m - 4) if reach > 1 and m > 0 and m != 2 else z_of(D64_ZERO)
    var mm = dfrom_int(m)
    var a0 = dadd(mm, D64_HALF)
    var a1 = dadd(a0, D64_ONE)
    var a2 = dadd(a0, D64_TWO)
    var factor1 = dmul(D64_TWO, a0)
    var factor2 = dmul(factor1, dmul(D64_TWO, a1))
    var c0 = z_of(D64_ONE)
    var c1 = c0
    var c2 = c0
    var b0 = z_of(D64_ZERO)
    var b1 = b0
    var b2 = b0
    var scale = D64_ONE
    for n in range(min(m, first), last + 1):  # small-loop(the degrees of one scalar: at most 10^6)
        var value = z_of(D64_ZERO)
        var slope = value
        var bend = value
        if n >= m:
            var k = n - m
            if k > 0:
                var next = _gegenbauer_step(c0, b0, k, a0, z)
                b0 = c0
                c0 = next
            if reach > 0 and k > 1:
                var next = _gegenbauer_step(c1, b1, k - 1, a1, z)
                b1 = c1
                c1 = next
            if reach > 1 and k > 2:
                var next = _gegenbauer_step(c2, b2, k - 2, a2, z)
                b2 = c2
                c2 = next
            if n == max(m, first):
                scale = _signed(assoc_scale(n, m, signed_m < 0, normalized), negative)
            elif n > first:
                scale = assoc_scale_step(scale, n, m, signed_m < 0, normalized)
            if n >= first:
                value = z_times(z_mul(power, c0), scale)
                if reach > 0:
                    var one = z_times(c1, factor1) if k > 0 else z_of(D64_ZERO)
                    slope = z_mul(power, one)
                    if m > 0:
                        slope = z_add(slope, z_times(z_mul(half_slope, z_mul(power2, c0)), mm))
                    if reach > 1:
                        var two = z_times(c2, factor2) if k > 1 else z_of(D64_ZERO)
                        bend = z_mul(power, two)
                        if m > 0:
                            bend = z_add(bend, z_times(z_mul(half_slope, z_mul(power2, one)), dmul(D64_TWO, mm)))
                            bend = z_add(bend, z_times(z_mul(power2, c0), _signed(mm, not outside)))
                        if m > 0 and m != 2:
                            bend = z_add(bend, z_times(z_mul(z_mul(z, z), z_mul(power4, c0)), dfrom_int(m * (m - 2))))
                        bend = z_times(bend, scale)
                    slope = z_times(slope, scale)
        if n >= first:
            var here = at + (n - first) * row
            _put_pair(value[0], value[1], single, d0, here)
            if reach > 0:
                _put_pair(slope[0], slope[1], single, d0, here + step)
            if reach > 1:
                _put_pair(bend[0], bend[1], single, d0, here + 2 * step)


@always_inline
def _element_stacked[OP: Int](plan: TailsP, u: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                              d3: TailsP):
    """Unit u of a stacked kernel (module note): one order at one element of the broadcast arguments, every degree and every
    derivative of it."""
    var inner = Int(plan[unsafe_offset=TP_C0])
    var j = u % inner
    var degrees = Int(plan[unsafe_offset=TP_C1])
    var orders = Int(plan[unsafe_offset=TP_FLAG])
    var word = Int(plan[unsafe_offset=TP_SEED])
    var reach = word >> 1
    var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
    var z: D64
    var beside = D64_ZERO  # the imaginary part
    comptime if OP == SX_ASSOC_LEGENDRE_Z:
        var both = _complex_operand(plan, 2, j, o2)
        beside = both[1]
        z = beside if disnan(beside) else both[0]
    else:
        z = _operand(plan, 2, j, o2)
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
    comptime if OP == SX_ASSOC_LEGENDRE_P or OP == SX_ASSOC_LEGENDRE_Z:
        # the branch 2 or 3 (SciPy's words); NaN for another
        var outside = deq(other, _THREE)
        served = served and (outside or deq(other, D64_TWO))
        if served:
            comptime if OP == SX_ASSOC_LEGENDRE_Z:
                if deq(beside, D64_ZERO) and deq(dabs(z), D64_ONE):
                    # the root is 0: the real functions' limits, written to the real words
                    _walk_assoc(first, last, m, reach, z, outside, (word & 1) != 0, single, 2 * u, 2 * row, 2 * step, d0)
                    for k in range((last - first + 1) * (reach + 1)):  # small-loop(their imaginary words)
                        var n = k // (reach + 1)
                        _put(D64_ZERO, single, d0, 2 * (u + n * row + (k - n * (reach + 1)) * step) + 1)
                    return
                _walk_assoc_z(first, last, m, reach, Z64(z, beside), outside, (word & 1) != 0, single, u, row, step, d0)
            else:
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
        elif OP == SX_ASSOC_LEGENDRE_Z:
            for k in range(reach + 1):  # small-loop(the value and its derivatives)
                _put_pair(D64_NAN, D64_NAN, single, d0, at + k * step)
        else:
            for k in range(reach + 1):  # small-loop(the value and its derivatives)
                _put(D64_NAN, single, d0, at + k * step)


@always_inline
def _element_second(plan: TailsP, j: Int, o2: TailsP, d0: TailsP, d1: TailsP):
    """Unit j of lqn: Q_n and Q_n' of every degree at element j of the argument, degree n written at n times the argument's
    count further. Upward where the degrees are too few for the recurrence's other solution to grow by more than e (all of
    them on the cut); else the ratios are walked down twice, first for the size of the lowest, then to write each."""
    var z = _operand(plan, 2, j, o2)
    var inner = Int(plan[unsafe_offset=TP_C0])
    var degrees = Int(plan[unsafe_offset=TP_C1])
    var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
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


def _second_first(z: Z64, outside: Bool) -> Z64:
    """Q_0(z): log((1 + z) / (1 - z)) / 2 in the unit circle, log((z + 1) / (z - 1)) / 2 `outside` it, principal."""
    if not outside:
        return z_times(z_sub(z_log1p(z), z_log1p(Z64(dneg(z[0]), dneg(z[1])))), D64_HALF)
    var turned = dlt(z[0], D64_ZERO)  # Q_0 is odd: from the half plane where 2 / (z - 1) is not near -1
    var at = Z64(dneg(z[0]), dneg(z[1])) if turned else z
    var r = z_times(z_log1p(z_div(z_of(D64_TWO), Z64(dsub(at[0], D64_ONE), at[1]))), D64_HALF)
    return Z64(dneg(r[0]), dneg(r[1])) if turned else r


@always_inline
def _put_second[OP: Int](value: Z64, slope: Z64, d0: TailsP, d1: TailsP, at: Int):
    comptime if OP == SX_LQMN_Z:
        _put_pair(value[0], value[1], False, d0, at)
        _put_pair(slope[0], slope[1], False, d1, at)
    else:
        _put(value[0], False, d0, at)
        _put(slope[0], False, d1, at)


@always_inline
def _element_second_orders[OP: Int](plan: TailsP, u: Int, o2: TailsP, d0: TailsP, d1: TailsP):
    """Unit u of lqmn, and of lqn at a complex z: Q_n^m and its derivative of one degree n at one element of the argument, every
    order m from 0 (TP_FLAG of them), order m written at m times the degrees' and the argument's count further. In the unit
    circle Q_n is walked up in n, where it is the solution that grows; outside it falls: there the ratios are walked down
    from a degree whose own is forgotten to exp(-40) and Q_n is Q_0 times them. Q_n^1 is n (z Q_n - Q_n-1) over the root of
    +-(1 - z^2), and the orders are walked up (DLMF 14.10.1, 14.10.6). A power of 2^512 taken out is put back at the write."""
    var inner = Int(plan[unsafe_offset=TP_C0])
    var degrees = Int(plan[unsafe_offset=TP_C1])
    var orders = Int(plan[unsafe_offset=TP_FLAG])
    var n = u // inner
    var row = degrees * inner
    var z = _complex_operand(plan, 2, u - n * inner, o2)
    var size = z_size(z)
    var is_end = deq(z[1], D64_ZERO) and deq(dabs(z[0]), D64_ONE)
    if disnan(z[0]) or disnan(z[1]) or size == D64_INF or is_end:
        var nothing = z_of(D64_ZERO if size == D64_INF else D64_NAN)
        var negative = is_end and dlt(z[0], D64_ZERO)
        for m in range(orders):  # small-loop(the orders of one scalar)
            var value = nothing
            var slope = nothing
            if is_end:  # the infinities, Q_n^m(-x) = -(-1)^(n + m) Q_n^m(x), of the sign (-1)^m at 1
                value = z_of(_signed(D64_INF, (n & 1) == 0 if negative else (m & 1) != 0))
                slope = z_of(_signed(D64_INF, negative and (n & 1) != 0))
            _put_second[OP](value, slope, d0, d1, m * row + u)
        return
    var outside = dgt(size, D64_ONE)
    var below = Z64(dsub(D64_ONE, z[0]), dneg(z[1]))
    if outside:
        below = Z64(dsub(z[0], D64_ONE), z[1])
    var root = z_mul(z_sqrt(below), z_sqrt(Z64(dadd(z[0], D64_ONE), z[1])))
    if outside and dlt(root[0], D64_ZERO):  # the principal root of z^2 - 1
        root = Z64(dneg(root[0]), dneg(root[1]))
    var spread = D64_ZERO
    if outside:  # Q_n falls like exp(-n spread)
        spread = dabs(z_log(z_add(z, root))[0])
    var here = _second_first(z, outside)
    var before = z_of(D64_ZERO)
    var taken = 0
    if n > 0 and not dgt(dmul(spread, dfrom_int(n + 1)), D64_ONE):
        before = here
        here = z_sub(z_mul(z, here), z_of(D64_ONE))
        for k in range(2, n + 1):  # small-loop(the degrees of one scalar: at most 10^6)
            var next = z_sub(z_times(z_mul(z, here), dfrom_int(2 * k - 1)), z_times(before, dfrom_int(k - 1)))
            before = here
            here = z_times(next, ddiv(D64_ONE, dfrom_int(k)))
    elif n > 0:
        var top = n + dto_int(ddiv(dfrom_int(20), spread)) + 2
        var ratio = z_of(D64_ZERO)
        var last = ratio
        var product = here
        for k in range(top, 0, -1):  # small-loop(the degrees of one scalar and those above: at most some 2 10^7)
            var low = z_sub(z_times(z, dfrom_int(2 * k + 1)), z_times(ratio, dfrom_int(k + 1)))
            ratio = z_div(z_of(dfrom_int(k)), low)
            if k > n:
                continue
            if k == n:
                last = ratio
            product = z_mul(product, ratio)
            if dlt(z_spread(product), _UNDER) and not deq(z_spread(product), D64_ZERO):
                product = z_times(product, _UP)
                taken -= 1
        here = product
        before = z_div(here, last)
    var over = z_div(z_of(D64_ONE), root)
    var turn = z_mul(z, over)
    var degree = dfrom_int(n)
    # order 1, and the slope of order 0 from it
    var next = Z64(dneg(over[0]), dneg(over[1]))
    if n > 0:
        next = z_times(z_mul(z_sub(z_mul(z, here), before), over), degree)
    var slope = z_mul(next, over)
    if not outside:
        slope = Z64(dneg(slope[0]), dneg(slope[1]))
    var lower = here
    for m in range(orders):  # small-loop(the orders of one scalar: at most 10^6)
        if m > 0:
            if m > 1:
                var from_lower = z_times(lower, dmul(dfrom_int(n + m - 1), dfrom_int(n - m + 2)))
                var up = z_times(z_mul(turn, next), dfrom_int(-2 * (m - 1)))
                lower = next
                next = z_add(up, from_lower) if outside else z_sub(up, from_lower)
            var own = z_times(z_mul(z_mul(turn, over), next), dfrom_int(m))
            var step = z_times(z_mul(over, lower), dmul(dfrom_int(n + m), dfrom_int(n - m + 1)))
            slope = z_sub(step, own) if outside else z_add(step, own)
        var value = here if m == 0 else next
        _put_second[OP](Z64(px_grown(value[0], taken), px_grown(value[1], taken)),
                        Z64(px_grown(slope[0], taken), px_grown(slope[1], taken)), d0, d1, m * row + u)
        if taken < 0 and m > 0 and dgt(z_spread(next), _PAST):
            next = z_times(next, _DOWN)
            lower = z_times(lower, _DOWN)
            taken += 1


@always_inline
def _element_merge(plan: TailsP, c: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                   d2: TailsP, d3: TailsP):
    """Unit c of a merge: candidate c's place among the plan's TP_N values of `o0`, the earlier of two equal ones first; where
    it is below TP_C0 the value goes there, and its three whole numbers of `o1`, `o2` and `o3` beside it."""
    var mine = o0[unsafe_offset=c]
    var place = 0
    for j in range(Int(plan[unsafe_offset=TP_N])):  # small-loop(the candidates: at most some 2600)
        if dlt(o0[unsafe_offset=j], mine) or (j < c and deq(o0[unsafe_offset=j], mine)):
            place += 1
    if place < Int(plan[unsafe_offset=TP_C0]):
        d0[unsafe_offset=place] = mine
        d1[unsafe_offset=place] = o1[unsafe_offset=c]
        d2[unsafe_offset=place] = o2[unsafe_offset=c]
        d3[unsafe_offset=place] = o3[unsafe_offset=c]


@always_inline
def sx_element_z[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, d0: TailsP, d1: TailsP,
                          d2: TailsP, d3: TailsP):
    """Element i of a kernel of a complex argument: the operands as complex or real as lent; of a kernel of several functions the
    plan's TP_SEED names the function, and TP_C0 the slot of a polynomial's argument."""
    var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
    comptime if OP == SX_BESSEL_Z or OP == SX_BESSEL_DIFF_Z or OP == SX_SPHERICAL_Z:
        var which = Int(plan[unsafe_offset=TP_SEED])
        var v = _operand(plan, 0, i, o0)
        var z = _complex_operand(plan, 1, i, o1)
        var w: Z64
        comptime if OP == SX_BESSEL_Z:
            w = z_bessel(which, v, z)
        elif OP == SX_BESSEL_DIFF_Z:
            w = z_bessel_diff(which, v, z, _operand(plan, 2, i, o2))
        else:
            w = z_spherical(which, v, z, _operand(plan, 2, i, o2))
        _put_pair(w[0], w[1], single, d0, i)
    elif OP == SX_AIRY_Z:
        var r = z_airy(_complex_operand(plan, 0, i, o0), Int(plan[unsafe_offset=TP_SEED]) != 0)
        _put_pair(r[0], r[1], single, d0, i)
        _put_pair(r[2], r[3], single, d1, i)
        _put_pair(r[4], r[5], single, d2, i)
        _put_pair(r[6], r[7], single, d3, i)
    elif OP == SX_HYP0F1_Z:
        var w = z_hyp0f1(_operand(plan, 0, i, o0), _complex_operand(plan, 1, i, o1))
        _put_pair(w[0], w[1], single, d0, i)
    elif OP == SX_HYPER_Z:
        var place = Int(plan[unsafe_offset=TP_C0])
        var a = _operand(plan, 0, i, o0)
        var b: D64
        var c = D64_ZERO
        var z: Z64
        if place == 1:  # the word of slot 2 is the form
            z = _complex_operand(plan, 1, i, o1)
            b = _operand(plan, 2, i, o2)
        else:
            b = _operand(plan, 1, i, o1)
            if place == 2:
                z = _complex_operand(plan, 2, i, o2)
            else:
                c = _operand(plan, 2, i, o2)
                z = _complex_operand(plan, 3, i, o3)
        var w = z_orthogonal(Int(plan[unsafe_offset=TP_SEED]), a, b, c, z)
        _put_pair(w[0], w[1], single, d0, i)
    elif OP == SX_ELLIPRJ_Z:
        var w = z_rj(_complex_operand(plan, 0, i, o0), _complex_operand(plan, 1, i, o1), _complex_operand(plan, 2, i, o2),
                     _complex_operand(plan, 3, i, o3))
        _put_pair(w[0], w[1], single, d0, i)
    else:
        var r = sx_eval_z[OP](
            _complex_operand(plan, 0, i, o0), _complex_operand(plan, 1, i, o1), _complex_operand(plan, 2, i, o2))
        _put_pair(r[0], r[1], single, d0, i)
        comptime if sx_results(OP) == 2:
            _put_pair(r[2], r[3], single, d1, i)


@always_inline
def sx_element_any[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, d0: TailsP,
                            d1: TailsP, d2: TailsP, d3: TailsP):
    """Element (or unit) i of a kernel of a group (`sx_group`), of whichever element step."""
    comptime if sx_is_z(OP):
        sx_element_z[OP](plan, i, o0, o1, o2, o3, d0, d1, d2, d3)
    elif OP == SX_ELLIP_HARM:  # the roots' signs in the plan
        _put(sx_ellip_harm(_operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2),
                           _operand(plan, 3, i, o3), _operand(plan, 4, i, o4), Int(plan[unsafe_offset=TP_SEED])),
             Int(plan[unsafe_offset=TP_OUT_F32]) != 0, d0, i)
    elif sx_is_five(OP):
        var r = sx_eval_five[OP](_operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2),
                                 _operand(plan, 3, i, o3), _operand(plan, 4, i, o4))
        var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
        _put(r[0], single, d0, i)
        comptime if sx_results(OP) == 2:
            _put(r[1], single, d1, i)
    elif sx_is_wide(OP):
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
    elif OP == SX_LQMN or OP == SX_LQMN_Z:
        _element_second_orders[OP](plan, i, o2, d0, d1)
    elif OP == SX_ZEROS_MERGE:
        _element_merge(plan, i, o0, o1, o2, o3, d0, d1, d2, d3)
    elif OP == SX_KELVIN:
        var parts = sx_kelvin_parts(_operand(plan, 0, i, o0), True, True)
        var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
        _put_pair(parts[0], parts[1], single, d0, i)
        _put_pair(parts[2], parts[3], single, d1, i)
        _put_pair(parts[4], parts[5], single, d2, i)
        _put_pair(parts[6], parts[7], single, d3, i)
    elif sx_is_stacked(OP):
        _element_stacked[OP](plan, i, o0, o1, o2, o3, d0, d1, d3)
    elif OP == SX_LAMBERTW:
        var z = _complex_operand(plan, 0, i, o0)
        var w = sx_lambertw(z[0], z[1], _operand(plan, 1, i, o1), _operand(plan, 2, i, o2))
        _put_pair(w[0], w[1], Int(plan[unsafe_offset=TP_OUT_F32]) != 0, d0, i)
    else:
        var r = sx_eval_wide[OP](
            _operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2), _operand(plan, 3, i, o3), i)
        var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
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
