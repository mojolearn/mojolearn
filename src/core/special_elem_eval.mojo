# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF THE SPECIAL FUNCTIONS OF THE TABLE `mojolearn.special.elementwise.v1` (lane w744, 2026-12-23): the
operation codes, each one's formula (`sx_eval[OP]`, a compile-time choice: one formula per instantiated loop or kernel,
AGENTS.md part 6) and the element step (`sx_element[OP]`) that the host loop and the device kernel of
core/special_elem_entry.mojo both call, so the two columns run the same operations on the same words.

The mathematics is core/special_gamma_d64.mojo, special_erf_d64.mojo, special_elem_d64.mojo, special_bessel_d64.mojo and,
of lane w766, special_ellip_d64.mojo, special_orth_d64.mojo and special_hyper_d64.mojo, all over binary64 words. A float32 call evaluates them on the exactly widened arguments and rounds once, as SciPy's
float32 loops do, so its result is within half a unit in the last place of the float64 one.

THE PLAN AND THE OPERANDS are core/special_tails_eval.mojo's (`_operand`: a slot's mode, dtype, strides, or its constant
word), of which this table uses slots 0, 1 and 2, and slot 3 in the kernels of core/special_elem_wide.mojo (`sx_is_wide`:
four operands, an index, or more than two results). A public name whose function is another's at a fixed argument (j0 is jv
of order 0, exp1 is expn of order 1, the scaled Bessel functions a flag) has a code but no kernel: `sx_row` answers the
kernel that serves it and the constant words of the slots its caller does not give.

One operand that is complex (wofz, erfcx, erfi, dawsn): its elements are interleaved float32 or float64 pairs, its plan's
dtype word SX_C64 or SX_C128, and so are the result's. exact=True of comb, perm and the factorials is a kernel of whole numbers.
No state, no allocation, no launch.
"""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_TWO, dcanon
from core.special_bessel_d64 import sx_iv, sx_jv, sx_kv, sx_yv
from core.special_elem_d64 import (
    sx_agm, sx_cbrt, sx_cosdg, sx_cosm1, sx_exp2, sx_exp10, sx_expi, sx_expn, sx_exprel, sx_huber, sx_kl_div, sx_powm1,
    sx_pseudo_huber, sx_radian, sx_shichi, sx_sici, sx_sinc, sx_sindg, sx_spence, sx_tandg,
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
from core.special_hyper_d64 import sx_hyp0f1, sx_hyp1f1, sx_hyperu
from core.special_orth_d64 import (
    sx_eval_chebyt, sx_eval_chebyu, sx_eval_gegenbauer, sx_eval_genlaguerre, sx_eval_hermite, sx_eval_legendre,
)
from core.special_tails_eval import TailsP, TP_DTYPE, TP_OPS, TP_OUT_F32, TD_F32, _operand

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
#: one past the public codes
comptime SX_END = 101
#: the kernels from SX_INNER on have no public code of their own: a call reaches them by an argument (exact=True, a complex
#: z), chosen once at admission (`sx_exact_kernel`, `sx_complex_kernel`)
comptime SX_INNER = 1000
comptime SX_COMB_EXACT = 1000
comptime SX_PERM_EXACT = 1001
comptime SX_FACTORIALK_EXACT = 1002
comptime SX_ERFCX_Z = 1003
comptime SX_ERFI_Z = 1004
comptime SX_DAWSN_Z = 1005
comptime SX_KERNEL_LIMIT = 1006

#: the operands a function takes at most
comptime SX_OPERANDS = 4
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
def sx_is_indexed(op: Int) -> Bool:
    """Kernel `op` answers element i of a sequence its parameters define: a node of a Gauss rule."""
    return op >= SX_ROOTS_JACOBI and op <= SX_ROOTS_CHEBYU


@always_inline
def sx_is_wide(op: Int) -> Bool:
    """Kernel `op` takes four operands or an index, or answers more than two results: it runs `sx_element_wide`
    (core/special_elem_wide.mojo) in place of `sx_element`."""
    return (op == SX_ELLIPJ or op == SX_ELLIPRJ or op == SX_EVAL_JACOBI or op == SX_EVAL_SH_JACOBI or op == SX_HYP2F1
            or sx_is_indexed(op))


def sx_row(op: Int) -> SxRow:
    """Code `op`'s row (once per call; a code of the table)."""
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
    if op == SX_ELLIPJ:
        return 4
    return 2 if op == SX_FRESNEL or op == SX_SHICHI or op == SX_SICI or sx_is_indexed(op) else 1


@always_inline
def sx_is_complex(op: Int) -> Bool:
    """Kernel `op` answers complex elements."""
    return op == SX_WOFZ or (op >= SX_ERFCX_Z and op <= SX_DAWSN_Z)


@always_inline
def sx_is_exact(op: Int) -> Bool:
    """Kernel `op` answers int64 elements."""
    return op >= SX_COMB_EXACT and op <= SX_FACTORIALK_EXACT


@always_inline
def sx_has_flags(op: Int) -> Bool:
    """Kernel `op` may refuse an element: it raises one of SX_FLAG_WORDS words, and the call is refused."""
    return sx_is_exact(op) or op == SX_MULTIGAMMALN


def sx_exact_kernel(kernel: Int) -> Int:
    """The int64 kernel of comb, perm and the factorials' float64 one."""
    if kernel == SX_COMB:
        return SX_COMB_EXACT
    return SX_PERM_EXACT if kernel == SX_PERM else SX_FACTORIALK_EXACT


def sx_complex_kernel(kernel: Int) -> Int:
    """The kernel a complex argument takes instead of `kernel` (itself for wofz), 0 where there is none."""
    if kernel == SX_ERFCX:
        return SX_ERFCX_Z
    if kernel == SX_ERFI:
        return SX_ERFI_Z
    if kernel == SX_DAWSN:
        return SX_DAWSN_Z
    return SX_WOFZ if kernel == SX_WOFZ else 0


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
        d0[i] = count[0]
        if count[1] == SX_NOT_WHOLE:
            d1[0] = UInt64(1)
        elif count[1] == SX_TOO_LARGE:
            d1[1] = UInt64(1)
    elif sx_is_complex(OP):
        # the one operand has the result's shape: element i of it, complex or real as given
        var x: D64
        var y = D64_ZERO
        var kind = Int(plan[TP_OPS + TP_DTYPE])
        if kind == SX_C64:
            var pair = o0.bitcast[UInt32]()
            x = f32_to_f64_bits(UInt64(pair[2 * i]))
            y = f32_to_f64_bits(UInt64(pair[2 * i + 1]))
        elif kind == SX_C128:
            x = o0[2 * i]
            y = o0[2 * i + 1]
        else:
            x = _operand(plan, 0, i, o0)
        var w = sx_eval[OP](x, y, D64_ZERO)
        if Int(plan[TP_OUT_F32]) != 0:
            var to = d0.bitcast[UInt32]()
            to[2 * i] = f64_to_f32_bits(dcanon(w[0]))
            to[2 * i + 1] = f64_to_f32_bits(dcanon(w[1]))
        else:
            d0[2 * i] = dcanon(w[0])
            d0[2 * i + 1] = dcanon(w[1])
    else:
        var a = _operand(plan, 0, i, o0)
        var b = _operand(plan, 1, i, o1)
        comptime if OP == SX_MULTIGAMMALN:
            if sx_multigammaln_refuses(a, b):
                d1[0] = UInt64(1)
        var r = sx_eval[OP](a, b, _operand(plan, 2, i, o2))
        var single = Int(plan[TP_OUT_F32]) != 0
        if single:
            d0.bitcast[UInt32]()[i] = f64_to_f32_bits(dcanon(r[0]))
        else:
            d0[i] = dcanon(r[0])
        comptime if sx_results(OP) == 2:
            if single:
                d1.bitcast[UInt32]()[i] = f64_to_f32_bits(dcanon(r[1]))
            else:
                d1[i] = dcanon(r[1])
