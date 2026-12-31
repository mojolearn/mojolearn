# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF THE SPECIAL FUNCTIONS OF THE TABLE `mojolearn.special.elementwise.v1` (lane w744, 2026-12-23): the
operation codes, each one's formula (`sx_eval[OP]`, a compile-time choice: one formula per instantiated loop or kernel,
AGENTS.md part 6) and the element step (`sx_element[OP]`) that the host loop and the device kernel of
core/special_elem_entry.mojo both call, so the two columns run the same operations on the same words.

The mathematics is core/special_gamma_d64.mojo, special_erf_d64.mojo, special_elem_d64.mojo, special_bessel_d64.mojo and,
of lane w766, special_ellip_d64.mojo, special_orth_d64.mojo, special_hyper_d64.mojo, special_bessel_more_d64.mojo,
special_dist_d64.mojo and special_legendre_d64.mojo, all over binary64 words. A float32 call evaluates them on the exactly
widened arguments and rounds once, as SciPy's float32 loops do, so its result is within half a unit in the last place of
the float64 one.

THE PLAN AND THE OPERANDS are core/special_tails_eval.mojo's (`_operand`: a slot's mode, dtype, strides, or its constant
word), of which this table uses slots 0, 1 and 2, and slot 3 in the kernels of core/special_elem_wide.mojo (`sx_is_wide`:
four operands, an index, or more than two results). A public name whose function is another's at a fixed argument (j0 is jv
of order 0, exp1 is expn of order 1, the scaled Bessel functions a flag) has a code but no kernel: `sx_row` answers the
kernel that serves it and the constant words of the slots its caller does not give.

A complex operand's elements are interleaved float32 or float64 pairs, its plan's dtype word SX_C64 or SX_C128, and so are the
result's: wofz, erfcx, erfi and dawsn here, the others by kernels of their own (`sx_is_z`: core/special_elem_z64.mojo,
special_bessel_z64.mojo and special_hyper_z64.mojo), so that a real call's kernel stays as it is. exact=True of comb, perm and the factorials is a kernel of whole numbers.
No state, no allocation, no launch.
"""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_TWO, dcanon
from core.special_bessel_d64 import sx_iv, sx_jv, sx_kv, sx_yv
from core.special_elem_d64 import (
    sx_agm, sx_cbrt, sx_cosdg, sx_cosm1, sx_exp2, sx_exp10, sx_expi, sx_expn, sx_exprel, sx_huber, sx_kl_div, sx_powm1,
    sx_pseudo_huber, sx_radian, sx_round, sx_shichi, sx_sici, sx_sinc, sx_sindg, sx_spence, sx_tandg,
)
from core.special_ellip_d64 import (
    sx_ellipe, sx_ellipeinc, sx_ellipk, sx_ellipkinc, sx_rc, sx_rd, sx_rf, sx_rg,
)
from core.special_erf_d64 import (
    sx_dawsn, sx_dawsn_complex, sx_erfcinv, sx_erfcx, sx_erfcx_complex, sx_erfi, sx_erfi_complex, sx_erfinv, sx_fresnel,
    sx_voigt_profile, sx_wofz,
)
from core.special_gamma_d64 import (
    sx_beta, sx_binom, sx_comb, sx_comb_exact, sx_factorialk, sx_factorialk_exact, sx_gamma, sx_gammasgn, sx_loggamma,
    sx_multigammaln, sx_multigammaln_refuses, sx_perm, sx_perm_exact, sx_poch, sx_rgamma, SX_NOT_WHOLE, SX_TOO_LARGE,
)
from core.special_bessel_more_d64 import sx_diff, sx_spherical, sx_struve, BD_I, BD_J, BD_K, BD_Y
from core.special_cylinder_d64 import sx_stirling2_exact
from core.special_dist_d64 import (
    sx_bdtri, sx_boxcox, sx_kolmogi, sx_kolmogorov, sx_nbdtri, sx_owens_t, sx_pdtr, sx_pdtri, sx_smirnov, sx_smirnovi,
    sx_wrightomega, sx_zetac,
)
from core.special_hyper_d64 import sx_hyp0f1, sx_hyp1f1, sx_hyperu
from core.special_legendre_d64 import sx_lpmv
from core.special_orth_d64 import (
    sx_eval_chebyt, sx_eval_chebyu, sx_eval_gegenbauer, sx_eval_genlaguerre, sx_eval_hermite, sx_eval_legendre,
)
from core.special_orth_slope_d64 import (
    ORTH_SLOPE_GEGENBAUER, ORTH_SLOPE_GENLAGUERRE, ORTH_SLOPE_JACOBI, ORTH_SLOPE_SH_JACOBI,
)
from core.tails_d64 import d_log_ndtr
from core.tails_plan import TP_DTYPE, TP_OPS, TP_OUT_F32, TD_F32, _operand
from core.words_up import TailsP

comptime SX_GAMMA = 1
comptime SX_LOGGAMMA = 2
comptime SX_RGAMMA = 3
comptime SX_GAMMASGN = 4
comptime SX_BETA = 5
comptime SX_BETALN = 6
comptime SX_POCH = 7
comptime SX_MULTIGAMMALN = 8
comptime SX_BINOM = 9
comptime SX_COMB = 10
comptime SX_PERM = 11
comptime SX_FACTORIALK = 12
comptime SX_ERFINV = 13
comptime SX_ERFCINV = 14
comptime SX_ERFCX = 15
comptime SX_ERFI = 16
comptime SX_DAWSN = 17
comptime SX_WOFZ = 18
comptime SX_VOIGT_PROFILE = 19
comptime SX_FRESNEL = 20
comptime SX_KL_DIV = 21
comptime SX_HUBER = 22
comptime SX_PSEUDO_HUBER = 23
comptime SX_CBRT = 24
comptime SX_EXP2 = 25
comptime SX_EXP10 = 26
comptime SX_COSM1 = 27
comptime SX_POWM1 = 28
comptime SX_SINC = 29
comptime SX_EXPREL = 30
comptime SX_SINDG = 31
comptime SX_COSDG = 32
comptime SX_TANDG = 33
comptime SX_COTDG = 34
comptime SX_RADIAN = 35
comptime SX_AGM = 36
comptime SX_EXPI = 37
comptime SX_EXPN = 38
comptime SX_SHICHI = 39
comptime SX_SICI = 40
comptime SX_SPENCE = 41
comptime SX_JV = 42
comptime SX_YV = 43
comptime SX_IV = 44
comptime SX_KV = 45
# a code has a kernel of its own where `sx_row` answers the code itself (`sx_is_kernel`); the others run another's
comptime SX_FACTORIAL = 46
comptime SX_FACTORIAL2 = 47
comptime SX_EXP1 = 48
comptime SX_J0 = 49
comptime SX_J1 = 50
comptime SX_Y0 = 51
comptime SX_Y1 = 52
comptime SX_IVE = 53
comptime SX_I0E = 54
comptime SX_I1 = 55
comptime SX_I1E = 56
comptime SX_K0E = 57
comptime SX_K1E = 58
comptime SX_KVV = 59  # the public kv (SX_KV, 45, is the kernel's code, which the public kn has)
comptime SX_KVE = 60
comptime SX_K0 = 61
comptime SX_K1 = 62
# lane w766: elliptic integrals and functions (core/special_ellip_d64.mojo)
comptime SX_ELLIPK = 63
comptime SX_ELLIPKM1 = 64
comptime SX_ELLIPKINC = 65
comptime SX_ELLIPE = 66
comptime SX_ELLIPEINC = 67
comptime SX_ELLIPJ = 68
comptime SX_ELLIPRC = 69
comptime SX_ELLIPRD = 70
comptime SX_ELLIPRF = 71
comptime SX_ELLIPRG = 72
comptime SX_ELLIPRJ = 73
# orthogonal polynomials (core/special_orth_d64.mojo)
comptime SX_EVAL_LEGENDRE = 74
comptime SX_EVAL_SH_LEGENDRE = 75
comptime SX_EVAL_CHEBYT = 76
comptime SX_EVAL_CHEBYC = 77
comptime SX_EVAL_SH_CHEBYT = 78
comptime SX_EVAL_CHEBYU = 79
comptime SX_EVAL_CHEBYS = 80
comptime SX_EVAL_SH_CHEBYU = 81
comptime SX_EVAL_JACOBI = 82
comptime SX_EVAL_SH_JACOBI = 83
comptime SX_EVAL_GEGENBAUER = 84
comptime SX_EVAL_LAGUERRE = 85
comptime SX_EVAL_GENLAGUERRE = 86
comptime SX_EVAL_HERMITE = 87
comptime SX_EVAL_HERMITENORM = 88
# hypergeometric functions (core/special_hyper_d64.mojo)
comptime SX_HYP0F1 = 89
comptime SX_HYP1F1 = 90
comptime SX_HYP2F1 = 91
comptime SX_HYPERU = 92
# the Gauss rules: one element a node (`sx_is_indexed`)
comptime SX_ROOTS_JACOBI = 93
comptime SX_ROOTS_GEGENBAUER = 94
comptime SX_ROOTS_GENLAGUERRE = 95
comptime SX_ROOTS_LAGUERRE = 96
comptime SX_ROOTS_HERMITE = 97
comptime SX_ROOTS_HERMITENORM = 98
comptime SX_ROOTS_CHEBYT = 99
comptime SX_ROOTS_CHEBYU = 100
# on the Bessel functions (core/special_bessel_more_d64.mojo)
comptime SX_JVP = 101
comptime SX_YVP = 102
comptime SX_IVP = 103
comptime SX_KVP = 104
comptime SX_HANKEL1 = 105
comptime SX_HANKEL1E = 106
comptime SX_HANKEL2 = 107
comptime SX_HANKEL2E = 108
comptime SX_H1VP = 109
comptime SX_H2VP = 110
comptime SX_SPHERICAL_JN = 111
comptime SX_SPHERICAL_YN = 112
comptime SX_SPHERICAL_IN = 113
comptime SX_SPHERICAL_KN = 114
comptime SX_AIRY = 115
comptime SX_AIRYE = 116
comptime SX_STRUVE = 117
comptime SX_MODSTRUVE = 118
# their zeros: one element a zero (`sx_is_indexed`)
comptime SX_JN_ZEROS = 119
comptime SX_JNP_ZEROS = 120
comptime SX_YN_ZEROS = 121
comptime SX_YNP_ZEROS = 122
comptime SX_JNYN_ZEROS = 123
comptime SX_Y0_ZEROS = 124
comptime SX_Y1_ZEROS = 125
comptime SX_Y1P_ZEROS = 126
comptime SX_AI_ZEROS = 127
comptime SX_BI_ZEROS = 128
# distribution functions and the rest (core/special_dist_d64.mojo)
comptime SX_BDTR = 129
comptime SX_BDTRC = 130
comptime SX_BDTRI = 131
comptime SX_NBDTR = 132
comptime SX_NBDTRC = 133
comptime SX_NBDTRI = 134
comptime SX_PDTR = 135
comptime SX_PDTRC = 136
comptime SX_PDTRI = 137
comptime SX_KOLMOGOROV = 138
comptime SX_KOLMOGI = 139
comptime SX_SMIRNOV = 140
comptime SX_SMIRNOVI = 141
comptime SX_OWENS_T = 142
comptime SX_BOXCOX = 143
comptime SX_BOXCOX1P = 144
comptime SX_INV_BOXCOX = 145
comptime SX_INV_BOXCOX1P = 146
comptime SX_ZETAC = 147
comptime SX_WRIGHTOMEGA = 148
comptime SX_LAMBERTW = 149
comptime SX_BERNOULLI = 150
comptime SX_EULER = 151
# associated Legendre functions (core/special_legendre_d64.mojo): the stacked ones answer one more axis (`sx_is_stacked`)
comptime SX_LPMV = 152
comptime SX_LEGENDRE_P = 153
comptime SX_LEGENDRE_P_ALL = 154
comptime SX_ASSOC_LEGENDRE_P = 155
comptime SX_ASSOC_LEGENDRE_P_ALL = 156
comptime SX_SPH_LEGENDRE_P = 157
comptime SX_SPH_LEGENDRE_P_ALL = 158
comptime SX_SPH_HARM_Y = 159
comptime SX_SPH_HARM_Y_ALL = 160
# lane w766a: the second Legendre functions (both answers stacked over the degrees), the Kelvin functions and the integrals
# (core/special_kelvin_d64.mojo), jnjnp_zeros (two launches, core/special_elem_entry.mojo `_merged_zeros`)
comptime SX_LQN = 161
comptime SX_BER = 162
comptime SX_BEI = 163
comptime SX_KER = 164
comptime SX_KEI = 165
comptime SX_BERP = 166
comptime SX_BEIP = 167
comptime SX_KERP = 168
comptime SX_KEIP = 169
comptime SX_KELVIN = 170
comptime SX_ITJ0Y0 = 171
comptime SX_IT2J0Y0 = 172
comptime SX_ITI0K0 = 173
comptime SX_IT2I0K0 = 174
comptime SX_ITSTRUVE0 = 175
comptime SX_IT2STRUVE0 = 176
comptime SX_ITMODSTRUVE0 = 177
comptime SX_BESSELPOLY = 178
comptime SX_JNJNP_ZEROS = 179
# the Stirling numbers and the parabolic cylinder functions (core/special_cylinder_d64.mojo), Mathieu's and the spheroidal
# functions (core/special_wave_d64.mojo)
comptime SX_STIRLING2 = 180
comptime SX_MATHIEU_A = 181
comptime SX_MATHIEU_B = 182
comptime SX_MATHIEU_CEM = 183
comptime SX_MATHIEU_SEM = 184
comptime SX_PRO_CV = 185
comptime SX_OBL_CV = 186
comptime SX_PRO_ANG1 = 187
comptime SX_OBL_ANG1 = 188
comptime SX_PRO_RAD1 = 189
comptime SX_OBL_RAD1 = 190
comptime SX_PBDV = 191
comptime SX_PBVV = 192
comptime SX_PBWA = 193
# lane w792. The scaled J and Y, which differ from J and Y at a complex argument alone; log_ndtr (core/tails_d64.mojo)
comptime SX_JVE = 194
comptime SX_YVE = 195
comptime SX_LOG_NDTR = 196
# the modified Mathieu functions, the spheroidal functions of the second kind, those with a characteristic value given (a fifth
# operand), the characteristic values and Fourier coefficients in sequence (core/special_wave_d64.mojo)
comptime SX_MATHIEU_MODCEM1 = 197
comptime SX_MATHIEU_MODSEM1 = 198
comptime SX_MATHIEU_MODCEM2 = 199
comptime SX_MATHIEU_MODSEM2 = 200
comptime SX_PRO_RAD2 = 201
comptime SX_OBL_RAD2 = 202
comptime SX_PRO_ANG1_CV = 203
comptime SX_OBL_ANG1_CV = 204
comptime SX_PRO_RAD1_CV = 205
comptime SX_OBL_RAD1_CV = 206
comptime SX_PRO_RAD2_CV = 207
comptime SX_OBL_RAD2_CV = 208
comptime SX_PRO_CV_SEQ = 209
comptime SX_OBL_CV_SEQ = 210
comptime SX_MATHIEU_EVEN_COEF = 211
comptime SX_MATHIEU_ODD_COEF = 212
# the modified Fresnel integrals and the zeros of erf and Fresnel's (core/special_elem_z64.mojo), the integrals of the Airy
# functions and the zeros of the Kelvin functions (core/special_kelvin_d64.mojo)
comptime SX_MODFRESNELP = 213
comptime SX_MODFRESNELM = 214
comptime SX_ITAIRY = 215
comptime SX_BER_ZEROS = 216
comptime SX_BEI_ZEROS = 217
comptime SX_KER_ZEROS = 218
comptime SX_KEI_ZEROS = 219
comptime SX_BERP_ZEROS = 220
comptime SX_BEIP_ZEROS = 221
comptime SX_KERP_ZEROS = 222
comptime SX_KEIP_ZEROS = 223
comptime SX_KELVIN_ZEROS = 224
comptime SX_ERF_ZEROS = 225
comptime SX_FRESNELC_ZEROS = 226
comptime SX_FRESNELS_ZEROS = 227
comptime SX_FRESNEL_ZEROS = 228
# Gauss rules on another interval: Chebyshev's (.._CHEBYC their kernel) and Jacobi's (.._SH_LEGENDRE)
comptime SX_ROOTS_CHEBYC = 229
comptime SX_ROOTS_CHEBYS = 230
comptime SX_ROOTS_SH_LEGENDRE = 231
comptime SX_ROOTS_SH_CHEBYT = 232
comptime SX_ROOTS_SH_CHEBYU = 233
comptime SX_ROOTS_SH_JACOBI = 234
comptime SX_ASSOC_LAGUERRE = 235
comptime SX_DIRIC = 236
comptime SX_TKLMBDA = 237
# sequences over the order at one argument
comptime SX_LMBDA = 238
comptime SX_RICCATI_JN = 239
comptime SX_RICCATI_YN = 240
comptime SX_PBDV_SEQ = 241
comptime SX_PBVV_SEQ = 242
# the distributions' inverses in a parameter (core/special_inverse_d64.mojo: IB_BDTRIK .. IB_CHDTRIV in this order), the
# noncentral distributions and theirs (the function, its argument, its parameters), and three inverses of other forms
comptime SX_BDTRIK = 243
comptime SX_CHDTRIV = 253
comptime SX_CHNDTR = 254
comptime SX_CHNDTRINC = 257
comptime SX_NCTDTR = 258
comptime SX_NCTDTRINC = 261
comptime SX_NCFDTR = 262
comptime SX_NCFDTRINC = 266
comptime SX_NRDTRIMN = 267
comptime SX_NDTRI_EXP = 269
comptime SX_GDTRIA = 270
comptime SX_GDTRIX = 271
comptime SX_WRIGHT_BESSEL = 272
comptime SX_LOG_WRIGHT_BESSEL = 273
comptime SX_PBDN_SEQ = 274
comptime SX_LQMN = 275
# the ellipsoidal harmonics (core/special_ellipsoidal_d64.mojo)
comptime SX_ELLIP_HARM = 276
comptime SX_ELLIP_HARM_2 = 277
comptime SX_ELLIP_NORMAL = 278
comptime SX_ROUND = 279
#: one past the public codes
comptime SX_END = 280
#: the kernels from SX_INNER on have no public code of their own: a call reaches them by an argument (exact=True, a complex
#: z), chosen once at admission (`sx_exact_kernel`, `sx_complex_kernel`)
comptime SX_INNER = 1000
comptime SX_COMB_EXACT = 1000
comptime SX_PERM_EXACT = 1001
comptime SX_FACTORIALK_EXACT = 1002
comptime SX_ERFCX_Z = 1003
comptime SX_ERFI_Z = 1004
comptime SX_DAWSN_Z = 1005
comptime SX_STIRLING2_EXACT = 1006
#: jnjnp_zeros' two launches: a zero by its order, kind and number, and the order of a list of them
comptime SX_ZERO_AT = 1007
comptime SX_ZEROS_MERGE = 1008
# the kernels of a complex argument (lane w792; `sx_is_z`). From SX_ERF_Z to SX_ZETA_Z a call comes from
# core/special_fn_entry.mojo, whose table holds the real function (core/special_elem_entry.mojo `special_elem_complex_call`)
comptime SX_ERF_Z = 1009
comptime SX_ERFC_Z = 1010
comptime SX_NDTR_Z = 1011
comptime SX_DIGAMMA_Z = 1012
comptime SX_LOG1P_Z = 1013
comptime SX_EXPM1_Z = 1014
comptime SX_XLOGY_Z = 1015
comptime SX_XLOG1PY_Z = 1016
comptime SX_ZETA_Z = 1017
comptime SX_LOG_NDTR_Z = 1018
comptime SX_GAMMA_Z = 1019
comptime SX_LOGGAMMA_Z = 1020
comptime SX_RGAMMA_Z = 1021
comptime SX_FRESNEL_Z = 1022
comptime SX_EXP1_Z = 1023
comptime SX_EXPI_Z = 1024
comptime SX_SHICHI_Z = 1025
comptime SX_SICI_Z = 1026
comptime SX_SPENCE_Z = 1027
comptime SX_WRIGHTOMEGA_Z = 1028
comptime SX_ELLIPRC_Z = 1029
comptime SX_ELLIPRD_Z = 1030
comptime SX_ELLIPRF_Z = 1031
comptime SX_ELLIPRG_Z = 1032
#: these five serve several functions each, named by the plan's word TP_SEED (`sx_word_z`): J, Y, I, K, H1, H2 and their scaled
#: forms; their derivatives; the spherical ones; Ai and Bi; 0F1; 1F1, 2F1 and the polynomials
comptime SX_BESSEL_Z = 1033
comptime SX_BESSEL_DIFF_Z = 1034
comptime SX_SPHERICAL_Z = 1035
comptime SX_AIRY_Z = 1036
comptime SX_HYP0F1_Z = 1037
comptime SX_HYPER_Z = 1038
#: the associated Legendre functions of a complex argument, a stacked kernel
comptime SX_ASSOC_LEGENDRE_Z = 1039
#: lqmn and lqn of a complex argument, a stacked kernel
comptime SX_LQMN_Z = 1040
#: the factorials with extend='complex' of a complex n or step, or of a negative step
comptime SX_FACTORIALK_Z = 1041
comptime SX_ELLIPRJ_Z = 1042
#: the zeros of Y_0, Y_1 and Y_1' off the real axis (complex=True), an indexed kernel
comptime SX_Y_ZEROS_Z = 1043
#: the derivative of eval_jacobi, eval_sh_jacobi, eval_gegenbauer or eval_genlaguerre in a parameter (`derivative`); slot 4
#: holds which (`sx_slope_word`)
comptime SX_EVAL_SLOPE = 1044
comptime SX_KERNEL_LIMIT = 1045

comptime _THREE = UInt64(0x4008000000000000)
#: the operands a function takes at most
comptime SX_OPERANDS = 5
#: the plan's dtype words of a complex operand (beside TD_F64 and TD_F32)
comptime SX_C64 = 3
comptime SX_C128 = 4
#: the words a refusing kernel raises: 0 an argument outside the domain, 1 a count that is no int64
comptime SX_FLAG_WORDS = 2


@fieldwise_init
struct SxRow(ImplicitlyCopyable, Movable):
    """How a public code runs: its kernel, the operands its caller gives (they fill the slots from `first` on), and the
    constant words of the slots the caller does not fill."""
    var kernel: Int
    var given: Int
    var first: Int
    var word0: D64
    var word1: D64
    var word2: D64


def _number_word(i: Int) -> D64:
    """The binary64 word of i in 0 .. 15, read from a table: the compiler evaluates `sx_row`, which holds words alone."""
    if i < 4:
        if i < 2:
            return D64_ONE if i == 1 else D64_ZERO
        return D64_TWO if i == 2 else _THREE
    if i >= 8:
        return UInt64(0x4020000000000000) + UInt64(i - 8) * UInt64(0x0002000000000000)
    return UInt64(0x4010000000000000) + UInt64(i - 4) * UInt64(0x0004000000000000)


def _row_newest(op: Int) -> SxRow:
    """`sx_row` from SX_JVE on. The words that tell the functions of one kernel apart are `sx_word3`'s and `sx_word4`'s; the
    sequences' are put in their slots by the entry."""
    var kernel = op
    var given = 1
    if op == SX_JVE or op == SX_YVE:  # (of a real argument: the scale is 1)
        kernel = SX_JV if op == SX_JVE else SX_YV
        given = 2
    elif op >= SX_MATHIEU_MODCEM1 and op <= SX_MATHIEU_MODSEM2:
        kernel = SX_MATHIEU_MODCEM1
        given = 3
    elif op == SX_PRO_RAD2 or op == SX_OBL_RAD2:
        given = 4
    elif op >= SX_PRO_ANG1_CV and op <= SX_OBL_RAD2_CV:
        given = 5
    elif op == SX_PRO_CV_SEQ or op == SX_OBL_CV_SEQ:
        kernel = SX_PRO_CV_SEQ
    elif op == SX_MATHIEU_EVEN_COEF or op == SX_MATHIEU_ODD_COEF:
        kernel = SX_MATHIEU_EVEN_COEF
    elif op == SX_MODFRESNELP or op == SX_MODFRESNELM:
        kernel = SX_MODFRESNELP
    elif op >= SX_BER_ZEROS and op <= SX_KELVIN_ZEROS:
        kernel = SX_BER_ZEROS
    elif op >= SX_ERF_ZEROS and op <= SX_FRESNELS_ZEROS:
        kernel = SX_ERF_ZEROS
    elif op == SX_ROOTS_SH_LEGENDRE or op == SX_ROOTS_SH_JACOBI:
        kernel = SX_ROOTS_SH_LEGENDRE
    elif op >= SX_ROOTS_CHEBYC and op <= SX_ROOTS_SH_JACOBI:
        kernel = SX_ROOTS_CHEBYC
    elif op == SX_ASSOC_LAGUERRE:
        kernel = SX_EVAL_GENLAGUERRE
        given = 3
    elif op == SX_DIRIC or op == SX_TKLMBDA:
        given = 2
    elif op == SX_RICCATI_YN:
        kernel = SX_RICCATI_JN
    elif op == SX_PBVV_SEQ:
        kernel = SX_PBDV_SEQ
    elif op >= SX_BDTRIK and op <= SX_CHDTRIV:
        kernel = SX_BDTRIK
        given = 2 if op == SX_BDTRIK + 7 or op >= SX_BDTRIK + 9 else 3  # stdtridf, pdtrik, chdtriv
    elif op >= SX_CHNDTR and op <= SX_CHNDTRINC:
        kernel = SX_CHNDTR
        given = 3
    elif op >= SX_NCTDTR and op <= SX_NCTDTRINC:
        kernel = SX_NCTDTR
        given = 3
    elif op >= SX_NCFDTR and op <= SX_NCFDTRINC:
        kernel = SX_NCFDTR
        given = 4
    elif op >= SX_NRDTRIMN and op <= SX_NDTRI_EXP:
        kernel = SX_NRDTRIMN
        given = 1 if op == SX_NDTRI_EXP else 3
    elif op == SX_GDTRIA or op == SX_GDTRIX:
        kernel = SX_GDTRIA
        given = 3
    elif op == SX_WRIGHT_BESSEL or op == SX_LOG_WRIGHT_BESSEL:
        kernel = SX_WRIGHT_BESSEL
        given = 3
    elif op >= SX_ELLIP_HARM and op <= SX_ELLIP_NORMAL:
        given = 4 if op == SX_ELLIP_NORMAL else 5
    return SxRow(kernel, given, 0, D64_ZERO, D64_ZERO, D64_ZERO)


def _row_last(op: Int) -> SxRow:
    """`_row_more` from SX_JVP on. Slot 2 of a derivative (jvp .. kvp, h1vp, h2vp, spherical_*) is the request's flag word; the
    parameters of the sequences and of the stacked functions are put in their slots by the entry; a fourth constant word is
    `sx_word3`'s."""
    if op >= SX_HANKEL1 and op <= SX_HANKEL2E:  # the form: 0 H1, 1 H1 scaled, 2 H2, 3 H2 scaled
        var form = D64_ZERO
        if op == SX_HANKEL1E:
            form = D64_ONE
        elif op == SX_HANKEL2:
            form = D64_TWO
        elif op == SX_HANKEL2E:
            form = _THREE
        return SxRow(SX_HANKEL1, 2, 0, D64_ZERO, D64_ZERO, form)
    if op == SX_H1VP or op == SX_H2VP:
        return SxRow(SX_H1VP, 2, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_AIRY or op == SX_AIRYE:
        return SxRow(SX_AIRY, 1, 0, D64_ZERO, D64_ONE if op == SX_AIRYE else D64_ZERO, D64_ZERO)
    if op == SX_STRUVE or op == SX_MODSTRUVE:
        return SxRow(SX_STRUVE, 2, 0, D64_ZERO, D64_ZERO, D64_ONE if op == SX_MODSTRUVE else D64_ZERO)
    if op >= SX_JN_ZEROS and op <= SX_YNP_ZEROS:
        return SxRow(SX_JN_ZEROS, 2, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op >= SX_Y0_ZEROS and op <= SX_Y1P_ZEROS:
        return SxRow(SX_Y0_ZEROS, 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_AI_ZEROS or op == SX_BI_ZEROS:
        return SxRow(SX_AI_ZEROS, 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_BERNOULLI or op == SX_EULER:
        return SxRow(SX_BERNOULLI, 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_BDTR or op == SX_BDTRC:
        return SxRow(SX_BDTR, 3, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_NBDTR or op == SX_NBDTRC:
        return SxRow(SX_NBDTR, 3, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_PDTR or op == SX_PDTRC:
        return SxRow(SX_PDTR, 2, 0, D64_ZERO, D64_ZERO, D64_ONE if op == SX_PDTRC else D64_ZERO)
    if op >= SX_BOXCOX and op <= SX_INV_BOXCOX1P:  # the form of `sx_boxcox`
        var form = D64_ZERO
        if op == SX_BOXCOX1P:
            form = D64_ONE
        elif op == SX_INV_BOXCOX:
            form = D64_TWO
        elif op == SX_INV_BOXCOX1P:
            form = _THREE
        return SxRow(SX_BOXCOX, 2, 0, D64_ZERO, D64_ZERO, form)
    if op >= SX_LEGENDRE_P and op <= SX_ASSOC_LEGENDRE_P_ALL:
        return SxRow(SX_ASSOC_LEGENDRE_P, 0, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_SPH_LEGENDRE_P or op == SX_SPH_LEGENDRE_P_ALL:
        return SxRow(SX_SPH_LEGENDRE_P, 0, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_SPH_HARM_Y or op == SX_SPH_HARM_Y_ALL:
        return SxRow(SX_SPH_HARM_Y, 0, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op >= SX_BER and op <= SX_KEIP:  # which of the eight (core/special_kelvin_d64.mojo `sx_kelvin_parts`)
        return SxRow(SX_BER, 1, 0, D64_ZERO, _number_word(op - SX_BER), D64_ZERO)
    if op >= SX_ITJ0Y0 and op <= SX_IT2I0K0:
        return SxRow(SX_ITJ0Y0, 1, 0, D64_ZERO, _number_word(op - SX_ITJ0Y0), D64_ZERO)
    if op >= SX_ITSTRUVE0 and op <= SX_ITMODSTRUVE0:
        return SxRow(SX_ITSTRUVE0, 1, 0, D64_ZERO, _number_word(op - SX_ITSTRUVE0), D64_ZERO)
    if op == SX_MATHIEU_A or op == SX_MATHIEU_B:
        return SxRow(SX_MATHIEU_A, 2, 0, D64_ZERO, D64_ZERO, D64_ONE if op == SX_MATHIEU_B else D64_ZERO)
    if op == SX_MATHIEU_CEM or op == SX_MATHIEU_SEM:
        return SxRow(SX_MATHIEU_CEM, 3, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_JNJNP_ZEROS:  # the first of its two launches (core/special_elem_entry.mojo `_merged_zeros`)
        return SxRow(SX_ZERO_AT, 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_PRO_CV or op == SX_OBL_CV:
        return SxRow(SX_PRO_CV, 3, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    var given = 2
    if op == SX_KOLMOGOROV or op == SX_KOLMOGI or op == SX_ZETAC or op == SX_WRIGHTOMEGA or op == SX_KELVIN:
        given = 1
    elif op >= SX_PRO_ANG1 and op <= SX_OBL_RAD1:
        given = 4
    elif op == SX_BESSELPOLY:
        given = 3
    elif op == SX_BDTRI or op == SX_NBDTRI or op == SX_LAMBERTW or op == SX_LPMV:
        given = 3
    return SxRow(op, given, 0, D64_ZERO, D64_ZERO, D64_ZERO)


def sx_word3(op: Int) -> D64:
    """The constant word of slot 3: 1 for the second Hankel function's derivative, the upper sums, Mathieu's se and the oblate
    characteristic value; the number of a function among its kernel's (`_row_newest`); else 0."""
    if op >= SX_MATHIEU_MODCEM1 and op < SX_END:
        if op <= SX_MATHIEU_MODSEM2:
            return _number_word(op - SX_MATHIEU_MODCEM1)
        if op == SX_MODFRESNELM or op == SX_GDTRIX or op == SX_LOG_WRIGHT_BESSEL:
            return D64_ONE
        if op >= SX_BDTRIK and op <= SX_CHDTRIV:
            return _number_word(op - SX_BDTRIK)
        if op >= SX_CHNDTR and op <= SX_CHNDTRINC:
            return _number_word(op - SX_CHNDTR)
        if op >= SX_NCTDTR and op <= SX_NCTDTRINC:
            return _number_word(op - SX_NCTDTR)
        if op >= SX_NRDTRIMN and op <= SX_NDTRI_EXP:
            return _number_word(op - SX_NRDTRIMN)
        return D64_ZERO
    var second = op == SX_H2VP or op == SX_BDTRC or op == SX_NBDTRC or op == SX_MATHIEU_SEM or op == SX_OBL_CV
    return D64_ONE if second else D64_ZERO


def sx_word4(op: Int) -> D64:
    """The constant word of slot 4: the number of a function of four operands among its kernel's, else 0."""
    return _number_word(op - SX_NCFDTR) if op >= SX_NCFDTR and op <= SX_NCFDTRINC else D64_ZERO


def sx_slope_word(op: Int, parameter: Int) -> D64:
    """Slot 4 of SX_EVAL_SLOPE for the derivative of function `op` in its parameter number `parameter`, 1 or 2: the number
    core/special_orth_slope_d64.mojo `sx_orth_slope` knows it by (ORTH_SLOPE_*, one after the other for a function of two)."""
    var first = ORTH_SLOPE_JACOBI
    if op == SX_EVAL_SH_JACOBI:
        first = ORTH_SLOPE_SH_JACOBI
    elif op == SX_EVAL_GEGENBAUER:
        first = ORTH_SLOPE_GEGENBAUER
    elif op == SX_EVAL_GENLAGUERRE:
        first = ORTH_SLOPE_GENLAGUERRE
    return _number_word(first + parameter - 1)


def _row_more(op: Int) -> SxRow:
    """`sx_row` of lane w766's codes. A polynomial's form word (shifted, halved) and Hermite's factor stand in slot 2; the
    rules' parameters are put in their slots by the entry (core/special_elem_entry.mojo `_admit_rule`)."""
    if op == SX_ELLIPKM1:
        return SxRow(SX_ELLIPK, 1, 0, D64_ZERO, D64_ONE, D64_ZERO)
    if op == SX_EVAL_SH_LEGENDRE:
        return SxRow(SX_EVAL_LEGENDRE, 2, 0, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_EVAL_CHEBYC:
        return SxRow(SX_EVAL_CHEBYT, 2, 0, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_EVAL_SH_CHEBYT:
        return SxRow(SX_EVAL_CHEBYT, 2, 0, D64_ZERO, D64_ZERO, D64_TWO)
    if op == SX_EVAL_CHEBYS:
        return SxRow(SX_EVAL_CHEBYU, 2, 0, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_EVAL_SH_CHEBYU:
        return SxRow(SX_EVAL_CHEBYU, 2, 0, D64_ZERO, D64_ZERO, D64_TWO)
    if op == SX_EVAL_HERMITE:
        return SxRow(SX_EVAL_HERMITE, 2, 0, D64_ZERO, D64_ZERO, D64_TWO)
    if op == SX_EVAL_HERMITENORM:
        return SxRow(SX_EVAL_HERMITE, 2, 0, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_ROOTS_JACOBI or op == SX_ROOTS_GEGENBAUER:
        return SxRow(SX_ROOTS_JACOBI, 3 if op == SX_ROOTS_JACOBI else 2, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_ROOTS_GENLAGUERRE or op == SX_ROOTS_LAGUERRE:
        return SxRow(SX_ROOTS_GENLAGUERRE, 2 if op == SX_ROOTS_GENLAGUERRE else 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_ROOTS_HERMITE or op == SX_ROOTS_HERMITENORM:
        return SxRow(SX_ROOTS_HERMITE, 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_ROOTS_CHEBYT or op == SX_ROOTS_CHEBYU:
        return SxRow(SX_ROOTS_CHEBYT, 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op >= SX_JVP:
        return _row_last(op)
    var given = 2
    if op == SX_ELLIPK or op == SX_ELLIPE:
        given = 1
    elif (op == SX_ELLIPRD or op == SX_ELLIPRF or op == SX_ELLIPRG or op == SX_EVAL_GEGENBAUER
            or op == SX_EVAL_GENLAGUERRE or op == SX_HYP1F1 or op == SX_HYPERU):
        given = 3
    elif op == SX_ELLIPRJ or op == SX_EVAL_JACOBI or op == SX_EVAL_SH_JACOBI or op == SX_HYP2F1:
        given = 4
    return SxRow(op, given, 0, D64_ZERO, D64_ZERO, D64_ZERO)


def sx_is_kernel(op: Int) -> Bool:
    """`op` has a kernel of its own (evaluated by the compiler, core/special_elem_entry.mojo `_run`)."""
    return (op >= SX_INNER and op < SX_KERNEL_LIMIT) or (op > 0 and op < SX_END and sx_row(op).kernel == op)


@always_inline
def sx_is_rule(op: Int) -> Bool:
    """Kernel `op` answers the nodes and weights of a Gauss rule."""
    return (op >= SX_ROOTS_JACOBI and op <= SX_ROOTS_CHEBYU) or (op >= SX_ROOTS_CHEBYC and op <= SX_ROOTS_SH_JACOBI)


@always_inline
def sx_is_indexed(op: Int) -> Bool:
    """Kernel `op` answers element i of a sequence its parameters define: a node of a Gauss rule, a zero, a number."""
    return (sx_is_rule(op) or (op >= SX_JN_ZEROS and op <= SX_BI_ZEROS) or op == SX_BERNOULLI
            or (op >= SX_PRO_CV_SEQ and op <= SX_MATHIEU_ODD_COEF) or (op >= SX_BER_ZEROS and op <= SX_FRESNEL_ZEROS)
            or (op >= SX_LMBDA and op <= SX_PBVV_SEQ) or op == SX_PBDN_SEQ or op == SX_Y_ZEROS_Z)


@always_inline
def sx_is_z(op: Int) -> Bool:
    """Kernel `op` takes a complex argument by the step `sx_element_z` (core/special_elem_wide.mojo)."""
    return (op >= SX_ERF_Z and op <= SX_HYPER_Z) or op == SX_FACTORIALK_Z or op == SX_ELLIPRJ_Z


@always_inline
def sx_is_five(op: Int) -> Bool:
    """Kernel `op` reads slot 4: a fifth operand or the word of `sx_word4`."""
    return ((op >= SX_PRO_ANG1_CV and op <= SX_OBL_RAD2_CV) or op == SX_NCFDTR or op == SX_ELLIP_HARM_2
            or op == SX_EVAL_SLOPE)


@always_inline
def sx_is_stacked(op: Int) -> Bool:
    """Kernel `op` answers its derivatives, or every degree and order, along leading axes of the result."""
    return (op == SX_ASSOC_LEGENDRE_P or op == SX_SPH_LEGENDRE_P or op == SX_SPH_HARM_Y or op == SX_LQN
            or op == SX_ASSOC_LEGENDRE_Z or op == SX_LQMN or op == SX_LQMN_Z)


@always_inline
def sx_is_wide(op: Int) -> Bool:
    """Kernel `op` takes four operands or an index, answers more than two results or complex ones from real operands, or is
    stacked: it runs `sx_element_wide` (core/special_elem_wide.mojo) in place of `sx_element`."""
    return (op == SX_ELLIPJ or op == SX_ELLIPRJ or op == SX_EVAL_JACOBI or op == SX_EVAL_SH_JACOBI or op == SX_HYP2F1
            or op == SX_HANKEL1 or op == SX_H1VP or op == SX_AIRY or op == SX_BDTR or op == SX_NBDTR or op == SX_LAMBERTW
            or (op >= SX_LQN and op < SX_END and op != SX_LOG_NDTR and op != SX_ROUND) or op == SX_ZERO_AT or op == SX_ZEROS_MERGE
            or sx_is_indexed(op) or sx_is_stacked(op) or sx_is_z(op))


#: one past the groups `sx_group` answers
comptime SX_GROUPS = 26


def _group_newest(kernel: Int) -> Int:
    """`sx_group` of lane w792's kernels, families whose members call one another's bodies, none of more functions than the largest
    group of the real ones (7: fifteen). 13 Mathieu's functions, 25 the spheroidal ones; 14 the zeros and integrals of the
    error, Fresnel, Airy and Kelvin functions, 24 the rules and sequences; 15 the inverses in a parameter, 16 the noncentral
    distributions; 20 the ellipsoidal harmonics. Of a complex argument: 17 gamma's family, the logarithms, zeta and the
    dilogarithm, 21 the error functions and the integrals made of them and of E_1, 22 Carlson's integrals, 18 the Bessel and
    Airy functions, 19 the hypergeometric ones, 23 the associated Legendre functions with lqmn's real form."""
    if kernel >= SX_ERF_Z:
        if (kernel >= SX_ELLIPRC_Z and kernel <= SX_ELLIPRG_Z) or kernel == SX_ELLIPRJ_Z:
            return 22
        if (kernel <= SX_NDTR_Z or kernel == SX_LOG_NDTR_Z or (kernel >= SX_FRESNEL_Z and kernel <= SX_SICI_Z)
                or kernel == SX_WRIGHTOMEGA_Z):
            return 21
        if kernel <= SX_SPENCE_Z or kernel == SX_FACTORIALK_Z:
            return 17
        if kernel <= SX_AIRY_Z or kernel == SX_Y_ZEROS_Z:
            return 18
        return 19 if kernel <= SX_HYPER_Z else 23
    if kernel <= SX_LOG_NDTR or kernel == SX_ROUND:
        return 0
    if kernel <= SX_MATHIEU_MODSEM2 or kernel == SX_MATHIEU_EVEN_COEF or kernel == SX_MATHIEU_ODD_COEF:
        return 13
    if kernel <= SX_OBL_CV_SEQ:
        return 25
    if kernel <= SX_FRESNEL_ZEROS:
        return 14
    if kernel <= SX_PBVV_SEQ or kernel == SX_PBDN_SEQ:
        return 24
    if kernel == SX_LQMN:  # beside its complex form
        return 23
    if kernel >= SX_ELLIP_HARM:
        return 20
    return 16 if kernel >= SX_CHNDTR and kernel <= SX_NCFDTRINC else 15


def sx_group(kernel: Int) -> Int:
    """The device kernel that holds `kernel`'s element loop beside its family's (lane w766a): a group of functions is one
    launch whose function word is compared once a thread, before its loop (core/special_group_run.mojo `k_special_group`),
    so an element runs one formula fixed at compile time, as in a kernel of its own (AGENTS.md part 6: no kernel chooses
    among formulas inside its arithmetic). A group is the functions that call the same bodies. 0: a kernel of its own, lane
    w744's functions and the kernels that may refuse. (The Stirling numbers are a group alone: they hold a row of 152 words a
    thread, a frame no other function should ask a device for.)"""
    if kernel == SX_ZERO_AT or kernel == SX_ZEROS_MERGE:
        return 6
    if kernel == SX_EVAL_SLOPE:  # beside the polynomials
        return 2
    if kernel >= SX_ERF_Z or (kernel >= SX_JVE and kernel < SX_END):
        return _group_newest(kernel)
    if kernel < SX_ELLIPK or kernel >= SX_INNER:
        return 0
    if kernel <= SX_ELLIPRJ:
        return 1
    if kernel <= SX_EVAL_HERMITENORM:
        return 2
    if kernel <= SX_HYPERU:
        return 3
    if kernel <= SX_ROOTS_CHEBYU:
        return 4
    if kernel <= SX_MODSTRUVE:
        return 5
    if kernel <= SX_BI_ZEROS or kernel == SX_BERNOULLI:
        return 6
    if kernel <= SX_LAMBERTW:
        return 7
    if kernel <= SX_LQN:
        return 8
    if kernel <= SX_BESSELPOLY:
        return 9
    if kernel == SX_STIRLING2:
        return 10
    return 12 if kernel >= SX_PBDV else 11


def sx_row(op: Int) -> SxRow:
    """Code `op`'s row (once per call; a code of the table, or a kernel of core/special_fn_entry.mojo's complex arguments)."""
    if op >= SX_ERF_Z:
        return SxRow(op, 2 if op == SX_XLOGY_Z or op == SX_XLOG1PY_Z else 1, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op >= SX_JVE:
        return _row_newest(op)
    if op == SX_FACTORIAL:
        return SxRow(SX_FACTORIALK, 1, 0, D64_ZERO, D64_ONE, D64_ZERO)
    if op == SX_FACTORIAL2:
        return SxRow(SX_FACTORIALK, 1, 0, D64_ZERO, D64_TWO, D64_ZERO)
    if op == SX_EXP1:
        return SxRow(SX_EXPN, 1, 1, D64_ONE, D64_ZERO, D64_ZERO)
    if op == SX_J0:
        return SxRow(SX_JV, 1, 1, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_J1:
        return SxRow(SX_JV, 1, 1, D64_ONE, D64_ZERO, D64_ZERO)
    if op == SX_Y0:
        return SxRow(SX_YV, 1, 1, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_Y1:
        return SxRow(SX_YV, 1, 1, D64_ONE, D64_ZERO, D64_ZERO)
    if op == SX_IVE:
        return SxRow(SX_IV, 2, 0, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_I0E:
        return SxRow(SX_IV, 1, 1, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_I1:
        return SxRow(SX_IV, 1, 1, D64_ONE, D64_ZERO, D64_ZERO)
    if op == SX_I1E:
        return SxRow(SX_IV, 1, 1, D64_ONE, D64_ZERO, D64_ONE)
    if op == SX_K0E:
        return SxRow(SX_KV, 1, 1, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_K1E:
        return SxRow(SX_KV, 1, 1, D64_ONE, D64_ZERO, D64_ONE)
    if op == SX_KVV:
        return SxRow(SX_KV, 2, 0, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_KVE:
        return SxRow(SX_KV, 2, 0, D64_ZERO, D64_ZERO, D64_ONE)
    if op == SX_K0:
        return SxRow(SX_KV, 1, 1, D64_ZERO, D64_ZERO, D64_ZERO)
    if op == SX_K1:
        return SxRow(SX_KV, 1, 1, D64_ONE, D64_ZERO, D64_ZERO)
    if op >= SX_ELLIPK:
        return _row_more(op)
    var given = 1
    if op == SX_VOIGT_PROFILE or op == SX_RADIAN:
        given = 3
    elif (op == SX_BETA or op == SX_BETALN or op == SX_POCH or op == SX_MULTIGAMMALN or op == SX_BINOM or op == SX_COMB
            or op == SX_PERM or op == SX_FACTORIALK or op == SX_KL_DIV or op == SX_HUBER or op == SX_PSEUDO_HUBER
            or op == SX_POWM1 or op == SX_AGM or op == SX_EXPN or op == SX_JV or op == SX_YV or op == SX_IV
            or op == SX_KV):
        given = 2
    return SxRow(op, given, 0, D64_ZERO, D64_ZERO, D64_ZERO)


@always_inline
def sx_results(op: Int) -> Int:
    """The arrays kernel `op` answers (a complex kernel's elements are one array)."""
    if (op == SX_ELLIPJ or op == SX_AIRY or op == SX_JNYN_ZEROS or op == SX_AI_ZEROS or op == SX_KELVIN
            or op == SX_ZEROS_MERGE or op == SX_ITAIRY or op == SX_AIRY_Z):
        return 4
    if (op == SX_LQN or op == SX_ITJ0Y0 or op == SX_MATHIEU_CEM or (op >= SX_PRO_ANG1 and op <= SX_PBWA)
            or (op >= SX_MATHIEU_MODCEM1 and op <= SX_OBL_RAD2_CV) or op == SX_MODFRESNELP or op == SX_FRESNEL_ZEROS
            or (op >= SX_LMBDA and op <= SX_PBVV_SEQ) or op == SX_PBDN_SEQ or op == SX_FRESNEL_Z or op == SX_SHICHI_Z or op == SX_SICI_Z
            or op == SX_LQMN or op == SX_LQMN_Z or op == SX_Y_ZEROS_Z):
        return 2
    return 2 if op == SX_FRESNEL or op == SX_SHICHI or op == SX_SICI or op == SX_Y0_ZEROS or sx_is_rule(op) else 1


@always_inline
def sx_is_complex(op: Int) -> Bool:
    """Kernel `op` answers complex elements."""
    return (op == SX_WOFZ or (op >= SX_ERFCX_Z and op <= SX_DAWSN_Z) or op == SX_HANKEL1 or op == SX_H1VP
            or op == SX_Y0_ZEROS or op == SX_LAMBERTW or op == SX_SPH_HARM_Y or op == SX_KELVIN or op == SX_MODFRESNELP
            or op == SX_ERF_ZEROS or op == SX_FRESNEL_ZEROS or op == SX_PBDN_SEQ or op == SX_ASSOC_LEGENDRE_Z
            or op == SX_LQMN_Z or op == SX_Y_ZEROS_Z or sx_is_z(op))


@always_inline
def sx_is_exact(op: Int) -> Bool:
    """Kernel `op` answers int64 elements."""
    return (op >= SX_COMB_EXACT and op <= SX_FACTORIALK_EXACT) or op == SX_STIRLING2_EXACT


@always_inline
def sx_has_flags(op: Int) -> Bool:
    """Kernel `op` may refuse an element: it raises one of SX_FLAG_WORDS words, and the call is refused."""
    return sx_is_exact(op) or op == SX_MULTIGAMMALN


def sx_exact_kernel(kernel: Int) -> Int:
    """The int64 kernel of comb, perm, stirling2 and the factorials' float64 one."""
    if kernel == SX_STIRLING2:
        return SX_STIRLING2_EXACT
    if kernel == SX_COMB:
        return SX_COMB_EXACT
    return SX_PERM_EXACT if kernel == SX_PERM else SX_FACTORIALK_EXACT


def sx_complex_kernel(op: Int, kernel: Int) -> Int:
    """The kernel function `op` takes for a complex argument instead of `kernel` (itself for wofz, lambertw and those that have no
    other argument), 0 where there is none (SciPy has none for the names of a fixed or whole order)."""
    if kernel == SX_LAMBERTW or kernel >= SX_ERF_Z:
        return kernel
    if op == SX_JV or op == SX_JVE or op == SX_YV or op == SX_YVE or op == SX_IV or op == SX_IVE or op == SX_KVV or op == SX_KVE:
        return SX_BESSEL_Z
    if kernel == SX_HANKEL1:
        return SX_BESSEL_Z
    if (op >= SX_JVP and op <= SX_KVP) or kernel == SX_H1VP:
        return SX_BESSEL_DIFF_Z
    if op >= SX_SPHERICAL_JN and op <= SX_SPHERICAL_KN:
        return SX_SPHERICAL_Z
    if kernel == SX_AIRY:
        return SX_AIRY_Z
    if kernel == SX_HYP0F1:
        return SX_HYP0F1_Z
    if (kernel == SX_HYP1F1 or kernel == SX_HYP2F1 or (kernel >= SX_EVAL_LEGENDRE and kernel <= SX_EVAL_GENLAGUERRE)):
        return SX_HYPER_Z
    if op == SX_EXP1:
        return SX_EXP1_Z
    if kernel >= SX_ELLIPRC and kernel <= SX_ELLIPRG:
        return SX_ELLIPRC_Z + kernel - SX_ELLIPRC
    if kernel == SX_ELLIPRJ:
        return SX_ELLIPRJ_Z
    if kernel == SX_FACTORIALK:
        return SX_FACTORIALK_Z
    if kernel == SX_GAMMA:
        return SX_GAMMA_Z
    if kernel == SX_LOGGAMMA:
        return SX_LOGGAMMA_Z
    if kernel == SX_RGAMMA:
        return SX_RGAMMA_Z
    if kernel == SX_LOG_NDTR:
        return SX_LOG_NDTR_Z
    if kernel == SX_FRESNEL:
        return SX_FRESNEL_Z
    if kernel == SX_EXPI:
        return SX_EXPI_Z
    if kernel == SX_SHICHI:
        return SX_SHICHI_Z
    if kernel == SX_SICI:
        return SX_SICI_Z
    if kernel == SX_SPENCE:
        return SX_SPENCE_Z
    if kernel == SX_WRIGHTOMEGA:
        return SX_WRIGHTOMEGA_Z
    if kernel == SX_ERFCX:
        return SX_ERFCX_Z
    if kernel == SX_ERFI:
        return SX_ERFI_Z
    if kernel == SX_DAWSN:
        return SX_DAWSN_Z
    return SX_WOFZ if kernel == SX_WOFZ else 0


def sx_word_z(op: Int, kernel: Int) -> Int:
    """The word that names function `op` to a kernel of several complex functions: core/special_bessel_z64.mojo's ZB_* (8 more: the
    scaled one), 1 for airye, core/special_hyper_z64.mojo's ZP_*. `kernel` is the real function's."""
    if op == SX_YV:
        return 1
    if op == SX_IV:
        return 2
    if op == SX_KVV:
        return 3
    if op == SX_JVE:
        return 8
    if op == SX_YVE:
        return 9
    if op == SX_IVE:
        return 10
    if op == SX_KVE:
        return 11
    if kernel == SX_HANKEL1:
        return (4 if op <= SX_HANKEL1E else 5) + (8 if op == SX_HANKEL1E or op == SX_HANKEL2E else 0)
    if op >= SX_JVP and op <= SX_KVP:
        return op - SX_JVP
    if kernel == SX_H1VP:
        return 5 if op == SX_H2VP else 4
    if op >= SX_SPHERICAL_JN and op <= SX_SPHERICAL_KN:
        return op - SX_SPHERICAL_JN
    if op == SX_AIRYE:
        return 1
    if kernel == SX_EVAL_CHEBYT:
        return 1
    if kernel == SX_EVAL_CHEBYU:
        return 2
    if kernel == SX_EVAL_GEGENBAUER:
        return 3
    if kernel == SX_EVAL_JACOBI:
        return 4
    if kernel == SX_EVAL_SH_JACOBI:
        return 5
    if kernel == SX_EVAL_GENLAGUERRE:
        return 6
    if kernel == SX_EVAL_LAGUERRE:
        return 7
    if kernel == SX_HYP2F1:
        return 8
    return 9 if kernel == SX_HYP1F1 else 0


@always_inline
def _one(x: D64) -> SIMD[DType.uint64, 2]:
    return SIMD[DType.uint64, 2](x, D64_ZERO)


@always_inline
def sx_eval[OP: Int](a: D64, b: D64, c: D64) -> SIMD[DType.uint64, 2]:
    """Kernel OP at the operands a, b, c (those it takes): its one result, or its two."""
    comptime if OP == SX_GAMMA:
        return _one(sx_gamma(a))
    elif OP == SX_LOGGAMMA:
        return _one(sx_loggamma(a))
    elif OP == SX_RGAMMA:
        return _one(sx_rgamma(a))
    elif OP == SX_GAMMASGN:
        return _one(sx_gammasgn(a))
    elif OP == SX_BETA:
        return _one(sx_beta(a, b, False))
    elif OP == SX_BETALN:
        return _one(sx_beta(a, b, True))
    elif OP == SX_POCH:
        return _one(sx_poch(a, b))
    elif OP == SX_MULTIGAMMALN:
        return _one(sx_multigammaln(a, b, c))
    elif OP == SX_BINOM:
        return _one(sx_binom(a, b))
    elif OP == SX_COMB:
        return _one(sx_comb(a, b, c))
    elif OP == SX_PERM:
        return _one(sx_perm(a, b))
    elif OP == SX_FACTORIALK:
        return _one(sx_factorialk(a, b, c))
    elif OP == SX_ERFINV:
        return _one(sx_erfinv(a))
    elif OP == SX_ERFCINV:
        return _one(sx_erfcinv(a))
    elif OP == SX_ERFCX:
        return _one(sx_erfcx(a))
    elif OP == SX_ERFI:
        return _one(sx_erfi(a))
    elif OP == SX_DAWSN:
        return _one(sx_dawsn(a))
    elif OP == SX_WOFZ:
        return sx_wofz(a, b)
    elif OP == SX_VOIGT_PROFILE:
        return _one(sx_voigt_profile(a, b, c))
    elif OP == SX_FRESNEL:
        return sx_fresnel(a)
    elif OP == SX_KL_DIV:
        return _one(sx_kl_div(a, b))
    elif OP == SX_HUBER:
        return _one(sx_huber(a, b))
    elif OP == SX_PSEUDO_HUBER:
        return _one(sx_pseudo_huber(a, b))
    elif OP == SX_CBRT:
        return _one(sx_cbrt(a))
    elif OP == SX_EXP2:
        return _one(sx_exp2(a))
    elif OP == SX_EXP10:
        return _one(sx_exp10(a))
    elif OP == SX_COSM1:
        return _one(sx_cosm1(a))
    elif OP == SX_POWM1:
        return _one(sx_powm1(a, b))
    elif OP == SX_SINC:
        return _one(sx_sinc(a))
    elif OP == SX_EXPREL:
        return _one(sx_exprel(a))
    elif OP == SX_ROUND:
        return _one(sx_round(a))
    elif OP == SX_SINDG:
        return _one(sx_sindg(a))
    elif OP == SX_COSDG:
        return _one(sx_cosdg(a))
    elif OP == SX_TANDG:
        return _one(sx_tandg(a, False))
    elif OP == SX_COTDG:
        return _one(sx_tandg(a, True))
    elif OP == SX_RADIAN:
        return _one(sx_radian(a, b, c))
    elif OP == SX_AGM:
        return _one(sx_agm(a, b))
    elif OP == SX_EXPI:
        return _one(sx_expi(a))
    elif OP == SX_EXPN:
        return _one(sx_expn(a, b))
    elif OP == SX_SHICHI:
        return sx_shichi(a)
    elif OP == SX_SICI:
        return sx_sici(a)
    elif OP == SX_SPENCE:
        return _one(sx_spence(a))
    elif OP == SX_JV:
        return _one(sx_jv(a, b))
    elif OP == SX_YV:
        return _one(sx_yv(a, b))
    elif OP == SX_IV:
        return _one(sx_iv(a, b, c))
    elif OP == SX_COMB_EXACT:
        return sx_comb_exact(a, b, c)
    elif OP == SX_PERM_EXACT:
        return sx_perm_exact(a, b)
    elif OP == SX_FACTORIALK_EXACT:
        return sx_factorialk_exact(a, b)
    elif OP == SX_STIRLING2_EXACT:
        return sx_stirling2_exact(a, b)
    elif OP == SX_ERFCX_Z:
        return sx_erfcx_complex(a, b)
    elif OP == SX_ERFI_Z:
        return sx_erfi_complex(a, b)
    elif OP == SX_DAWSN_Z:
        return sx_dawsn_complex(a, b)
    elif OP == SX_ELLIPK:
        return _one(sx_ellipk(a, b))
    elif OP == SX_ELLIPKINC:
        return _one(sx_ellipkinc(a, b))
    elif OP == SX_ELLIPE:
        return _one(sx_ellipe(a))
    elif OP == SX_ELLIPEINC:
        return _one(sx_ellipeinc(a, b))
    elif OP == SX_ELLIPRC:
        return _one(sx_rc(a, b))
    elif OP == SX_ELLIPRD:
        return _one(sx_rd(a, b, c))
    elif OP == SX_ELLIPRF:
        return _one(sx_rf(a, b, c))
    elif OP == SX_ELLIPRG:
        return _one(sx_rg(a, b, c))
    elif OP == SX_EVAL_LEGENDRE:
        return _one(sx_eval_legendre(a, b, c))
    elif OP == SX_EVAL_CHEBYT:
        return _one(sx_eval_chebyt(a, b, c))
    elif OP == SX_EVAL_CHEBYU:
        return _one(sx_eval_chebyu(a, b, c))
    elif OP == SX_EVAL_GEGENBAUER:
        return _one(sx_eval_gegenbauer(a, b, c))
    elif OP == SX_EVAL_LAGUERRE:
        return _one(sx_eval_genlaguerre(a, D64_ZERO, b))
    elif OP == SX_EVAL_GENLAGUERRE:
        return _one(sx_eval_genlaguerre(a, b, c))
    elif OP == SX_EVAL_HERMITE:
        return _one(sx_eval_hermite(a, b, c))
    elif OP == SX_HYP0F1:
        return _one(sx_hyp0f1(a, b))
    elif OP == SX_HYP1F1:
        return _one(sx_hyp1f1(a, b, c))
    elif OP == SX_HYPERU:
        return _one(sx_hyperu(a, b, c))
    elif OP == SX_JVP:
        return _one(sx_diff[BD_J](a, b, c))
    elif OP == SX_YVP:
        return _one(sx_diff[BD_Y](a, b, c))
    elif OP == SX_IVP:
        return _one(sx_diff[BD_I](a, b, c))
    elif OP == SX_KVP:
        return _one(sx_diff[BD_K](a, b, c))
    elif OP == SX_SPHERICAL_JN:
        return _one(sx_spherical[BD_J](a, b, c))
    elif OP == SX_SPHERICAL_YN:
        return _one(sx_spherical[BD_Y](a, b, c))
    elif OP == SX_SPHERICAL_IN:
        return _one(sx_spherical[BD_I](a, b, c))
    elif OP == SX_SPHERICAL_KN:
        return _one(sx_spherical[BD_K](a, b, c))
    elif OP == SX_STRUVE:
        return _one(sx_struve(a, b, c))
    elif OP == SX_BDTRI:
        return _one(sx_bdtri(a, b, c))
    elif OP == SX_NBDTRI:
        return _one(sx_nbdtri(a, b, c))
    elif OP == SX_PDTR:
        return _one(sx_pdtr(a, b, c))
    elif OP == SX_PDTRI:
        return _one(sx_pdtri(a, b))
    elif OP == SX_KOLMOGOROV:
        return _one(sx_kolmogorov(a))
    elif OP == SX_KOLMOGI:
        return _one(sx_kolmogi(a))
    elif OP == SX_SMIRNOV:
        return _one(sx_smirnov(a, b))
    elif OP == SX_SMIRNOVI:
        return _one(sx_smirnovi(a, b))
    elif OP == SX_OWENS_T:
        return _one(sx_owens_t(a, b))
    elif OP == SX_BOXCOX:
        return _one(sx_boxcox(a, b, c))
    elif OP == SX_ZETAC:
        return _one(sx_zetac(a))
    elif OP == SX_WRIGHTOMEGA:
        return _one(sx_wrightomega(a))
    elif OP == SX_LPMV:
        return _one(sx_lpmv(a, b, c))
    elif OP == SX_LOG_NDTR:
        return _one(d_log_ndtr(a))
    else:
        comptime assert OP == SX_KV, "core/special_elem_eval.mojo: unknown operation"
        return _one(sx_kv(a, b, c))


@always_inline
def sx_element[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, d0: TailsP, d1: TailsP):
    """Element i of kernel OP: read the operands, evaluate, write the canonical word of each result (or its float32
    rounding). `d1` is the second result's array, or the SX_FLAG_WORDS words of a kernel that may refuse (`sx_has_flags`:
    each word only ever goes from 0 to 1, so the order of the elements does not show); no other kernel reads it."""
    comptime if sx_is_exact(OP):
        var count = sx_eval[OP](_operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2))
        d0[unsafe_offset=i] = count[0]
        if count[1] == SX_NOT_WHOLE:
            d1[unsafe_offset=0] = UInt64(1)
        elif count[1] == SX_TOO_LARGE:
            d1[unsafe_offset=1] = UInt64(1)
    elif sx_is_complex(OP):
        # the one operand has the result's shape: element i of it, complex or real as given
        var x: D64
        var y = D64_ZERO
        var kind = Int(plan[unsafe_offset=TP_OPS + TP_DTYPE])
        if kind == SX_C64:
            var pair = o0.unsafe_bitcast[UInt32]()
            x = f32_to_f64_bits(UInt64(pair[unsafe_offset=2 * i]))
            y = f32_to_f64_bits(UInt64(pair[unsafe_offset=2 * i + 1]))
        elif kind == SX_C128:
            x = o0[unsafe_offset=2 * i]
            y = o0[unsafe_offset=2 * i + 1]
        else:
            x = _operand(plan, 0, i, o0)
        var w = sx_eval[OP](x, y, D64_ZERO)
        if Int(plan[unsafe_offset=TP_OUT_F32]) != 0:
            var to = d0.unsafe_bitcast[UInt32]()
            to[unsafe_offset=2 * i] = f64_to_f32_bits(dcanon(w[0]))
            to[unsafe_offset=2 * i + 1] = f64_to_f32_bits(dcanon(w[1]))
        else:
            d0[unsafe_offset=2 * i] = dcanon(w[0])
            d0[unsafe_offset=2 * i + 1] = dcanon(w[1])
    else:
        var a = _operand(plan, 0, i, o0)
        var b = _operand(plan, 1, i, o1)
        comptime if OP == SX_MULTIGAMMALN:
            if sx_multigammaln_refuses(a, b):
                d1[unsafe_offset=0] = UInt64(1)
        var r = sx_eval[OP](a, b, _operand(plan, 2, i, o2))
        var single = Int(plan[unsafe_offset=TP_OUT_F32]) != 0
        if single:
            d0.unsafe_bitcast[UInt32]()[unsafe_offset=i] = f64_to_f32_bits(dcanon(r[0]))
        else:
            d0[unsafe_offset=i] = dcanon(r[0])
        comptime if sx_results(OP) == 2:
            if single:
                d1.unsafe_bitcast[UInt32]()[unsafe_offset=i] = f64_to_f32_bits(dcanon(r[1]))
            else:
                d1[unsafe_offset=i] = dcanon(r[1])
