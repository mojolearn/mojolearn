# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF THE SPECIAL FUNCTIONS OF THE TABLE `mojolearn.special.elementwise.v1` (lane w744, 2026-12-23): the
operation codes, each one's formula (`sx_eval[OP]`, a compile-time choice: one formula per instantiated loop or kernel,
AGENTS.md part 6) and the element step (`sx_element[OP]`) that the host loop and the device kernel of
core/special_elem_entry.mojo both call, so the two columns run the same operations on the same words.

The mathematics is core/special_gamma_d64.mojo, special_erf_d64.mojo, special_elem_d64.mojo and special_bessel_d64.mojo,
all over binary64 words. A float32 call evaluates them on the exactly widened arguments and rounds once, as SciPy's
float32 loops do, so its result is within half a unit in the last place of the float64 one.

THE PLAN AND THE OPERANDS are core/special_tails_eval.mojo's (`_operand`: a slot's mode, dtype, strides, or its constant
word), of which this table uses slots 0, 1 and 2. A public name whose function is another's at a fixed argument (j0 is jv
of order 0, exp1 is expn of order 1, the scaled Bessel functions a flag) has a code past SX_KERNELS: `sx_row` answers the
kernel that serves it and the constant words of the slots its caller does not give.

One operand that is complex (wofz): its elements are interleaved float32 pairs, its plan's dtype word SX_C64.
No state, no allocation, no launch.
"""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_TWO, dcanon
from core.special_bessel_d64 import sx_iv, sx_jv, sx_kv, sx_yv
from core.special_elem_d64 import (
    sx_agm, sx_cbrt, sx_cosdg, sx_cosm1, sx_exp2, sx_exp10, sx_expi, sx_expn, sx_exprel, sx_huber, sx_kl_div, sx_powm1,
    sx_pseudo_huber, sx_radian, sx_shichi, sx_sici, sx_sinc, sx_sindg, sx_spence, sx_tandg,
)
from core.special_erf_d64 import (
    sx_dawsn, sx_erfcinv, sx_erfcx, sx_erfi, sx_erfinv, sx_fresnel, sx_voigt_profile, sx_wofz,
)
from core.special_gamma_d64 import (
    sx_beta, sx_binom, sx_comb, sx_factorialk, sx_gamma, sx_gammasgn, sx_loggamma, sx_multigammaln, sx_perm, sx_poch,
    sx_rgamma,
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
#: the codes with a kernel of their own are 1 .. SX_KERNELS - 1; the names below run one of them (`sx_row`)
comptime SX_KERNELS = 46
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
comptime SX_END = 59

#: the operands a function takes at most
comptime SX_OPERANDS = 3
#: the plan's dtype word of a complex64 operand (beside TD_F64 and TD_F32)
comptime SX_C64 = 3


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
    """The arrays kernel `op` answers (wofz's complex elements are one array)."""
    return 2 if op == SX_FRESNEL or op == SX_SHICHI or op == SX_SICI else 1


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
        return _one(sx_multigammaln(a, b))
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
    else:
        comptime assert OP == SX_KV, "core/special_elem_eval.mojo: unknown operation"
        return _one(sx_kv(a, b, c))


@always_inline
def sx_element[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, d0: TailsP, d1: TailsP):
    """Element i of kernel OP: read the operands, evaluate, write the canonical word of each result (or its float32
    rounding). `d1` is read by a kernel of two results only."""
    comptime if OP == SX_WOFZ:
        # the one operand has the result's shape: element i of it, complex or real as given
        var x: D64
        var y = D64_ZERO
        if Int(plan[TP_OPS + TP_DTYPE]) == SX_C64:
            var pair = o0.bitcast[UInt32]()
            x = f32_to_f64_bits(UInt64(pair[2 * i]))
            y = f32_to_f64_bits(UInt64(pair[2 * i + 1]))
        else:
            x = _operand(plan, 0, i, o0)
        var w = sx_eval[OP](x, y, D64_ZERO)
        var to = d0.bitcast[UInt32]()
        to[2 * i] = f64_to_f32_bits(dcanon(w[0]))
        to[2 * i + 1] = f64_to_f32_bits(dcanon(w[1]))
    else:
        var r = sx_eval[OP](_operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2))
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
