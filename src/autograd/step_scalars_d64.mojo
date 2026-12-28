# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FLOAT64 STEP SCALARS OF NADAM, RADAM AND ADAFACTOR, one body for the host and every GPU (the GradScaler's prepare
thread, autograd/nn_optim_ops.mojo OP_AMP_PREPARE64). PyTorch forms them in Python floats, so they are binary64 here
too, over core/d64_words.mojo's words: an Apple GPU has no float64 type, and an identical build's power is the library's
own on every column. Each formula is the host step's statement for statement (sequence/recurrent.mojo opt_scalars'
NAdam arm, autograd/amp_ops.mojo amp_radam_scalars, sequence/adafactor_update.mojo), every product pinned, so a scaled
fit takes the unscaled fit's steps bit for bit.

The two powers a step needs are taken in ONE loop (`_two_powers`): every call of a Metal kernel is inlined, and the
power stands once in the kernel for the three optimizers.

No launch, allocation or cell here: the caller reads and writes the cell."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, dneg, dmin, dlt, dfrom_int, dfrom_f32,
    dto_f32, dpow_inlined,
)

comptime STEP_NADAM = 0
comptime STEP_RADAM = 1
comptime STEP_ADAFACTOR = 2

comptime _C096 = bitcast[DType.uint64](Float64(0.96))
comptime _FOUR = UInt64(0x4010000000000000)
comptime _FIVE = UInt64(0x4014000000000000)


@always_inline
def _two_powers(b0: D64, p0: D64, b1: D64, p1: D64) -> SIMD[DType.uint64, 2]:
    var bases = SIMD[DType.uint64, 2](b0, b1)
    var powers = SIMD[DType.uint64, 2](p0, p1)
    var got = SIMD[DType.uint64, 2](D64_ONE, D64_ONE)
    for k in range(2):  # small-loop(the step's two powers: one site)
        got[k] = dpow_inlined(bases[k], powers[k])
    return got


@always_inline
def step_powers(kind: Int, taken: Int, f1: Float32, f2: Float32, momentum_decay: Float32,
                beta2_decay: D64) -> SIMD[DType.uint64, 2]:
    """The step's two powers at the one-based count `taken`: NAdam 0.96^(t md) and 0.96^((t + 1) md); RAdam b1^t and
    b2^t; Adafactor t^beta2_decay (and 1)."""
    var t = dfrom_int(taken)
    var b0 = t
    var p0 = beta2_decay
    var b1 = D64_ONE
    var p1 = D64_ZERO
    if kind == STEP_NADAM:
        var md = dfrom_f32(momentum_decay)
        b0 = _C096
        p0 = dmul(t, md)
        b1 = _C096
        p1 = dmul(dfrom_int(taken + 1), md)
    elif kind == STEP_RADAM:
        b0 = dfrom_f32(f1)
        p0 = t
        b1 = dfrom_f32(f2)
        p1 = t
    return _two_powers(b0, p0, b1, p1)


@always_inline
def nadam_mu(b1: Float32, power: D64) -> D64:
    """mu = b1 (1 - 0.5 0.96^(t md)), from the power."""
    return dmul(dfrom_f32(b1), dsub(D64_ONE, dmul(D64_HALF, power)))


@always_inline
def nadam_scalars(lr: Float32, mu: D64, mu_next: D64, mu_product: Float32) -> SIMD[DType.float32, 2]:
    """[-lr (1 - mu) / (1 - product), -lr mu_next / (1 - product mu_next)], `mu_product` this step's float32 product."""
    var rate = dneg(dfrom_f32(lr))
    var product = dfrom_f32(mu_product)
    return SIMD[DType.float32, 2](
        dto_f32(ddiv(dmul(rate, dsub(D64_ONE, mu)), dsub(D64_ONE, product))),
        dto_f32(ddiv(dmul(rate, mu_next), dsub(D64_ONE, dmul(product, mu_next)))),
    )


@always_inline
def radam_scalars(lr: Float32, b2: Float32, taken: Int, powers: SIMD[DType.uint64, 2]) -> SIMD[DType.float32, 2]:
    """[A, 1 when the step is rectified]: torch's _single_tensor_radam from b1^t and b2^t. With rho_inf = 2 / (1 - b2) -
    1 and rho_t = rho_inf - 2 t b2^t / (1 - b2^t): for rho_t > 5, A = lr rect sqrt(1 - b2^t) / (1 - b1^t), rect =
    sqrt((rho_t - 4)(rho_t - 2) rho_inf / ((rho_inf - 4)(rho_inf - 2) rho_t)); else A = lr / (1 - b1^t)."""
    var bc1 = dsub(D64_ONE, powers[0])
    var bc2 = dsub(D64_ONE, powers[1])
    var rho_inf = dsub(ddiv(D64_TWO, dsub(D64_ONE, dfrom_f32(b2))), D64_ONE)
    var rho_t = dsub(rho_inf, ddiv(dmul(dmul(D64_TWO, dfrom_int(taken)), powers[1]), bc2))
    var rate = dfrom_f32(lr)
    if dlt(_FIVE, rho_t):
        var num = dmul(dmul(dsub(rho_t, _FOUR), dsub(rho_t, D64_TWO)), rho_inf)
        var den = dmul(dmul(dsub(rho_inf, _FOUR), dsub(rho_inf, D64_TWO)), rho_t)
        var rect = dsqrt(ddiv(num, den))
        return SIMD[DType.float32, 2](dto_f32(ddiv(dmul(dmul(rate, rect), dsqrt(bc2)), bc1)), Float32(1.0))
    return SIMD[DType.float32, 2](dto_f32(ddiv(rate, bc1)), Float32(0.0))


@always_inline
def adafactor_scalars(lr: Float32, taken: Int, power: D64) -> SIMD[DType.float32, 2]:
    """[t^beta2_decay, min(lr, 1 / sqrt(t))]."""
    return SIMD[DType.float32, 2](
        dto_f32(power), dto_f32(dmin(dfrom_f32(lr), ddiv(D64_ONE, dsqrt(dfrom_int(taken))))),
    )
