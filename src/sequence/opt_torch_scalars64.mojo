# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEP SCALARS PyTorch FORMS IN FLOAT64, ONE BODY FOR THE HOST AND FOR A KERNEL (lane w995 audit, 2026-12-28).

NAdam's and RAdam's step scalars (torch/optim/nadam.py `_single_tensor_nadam`, radam.py `_single_tensor_radam`) and
Adafactor's (torch/optim/_adafactor.py) are Python floats there. The compiled fit, a bound optimizer, the optimizers
over arrays and a session's optimizers compute them on the host at the step's count; the GradScaler computes them in a
device thread, because only the device knows how many steps were taken (a step whose gradient is not finite is
skipped). NAdam's statements stood three times (sequence/recurrent.mojo opt_scalars, autograd/optim.mojo
optimizer_scalars, autograd/amp_ops.mojo op_amp_prepare64) and the device thread held Float64 values and the host's
power, so a scaled fit of the three optimizers was refused on an Apple GPU and on every GPU of an `identical` build.

Here they are written once over core/d64_words.mojo's words: the binary64 unit on the host, NVIDIA and AMD, integer
arithmetic of the same words on an Apple GPU. IEEE 754 fixes every sum, product, quotient and square root, and the one
power is one function on every column (`dpow`), so a scaled step's scalars are the unscaled step's at the same count,
bit for bit, on every column. beta^t is taken by squaring as `torch_beta_power` takes it in float32. Host cost: a few
dozen operations once a step; nothing here allocates, launches or loops over data."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, dadd, ddiv, dfrom_f32, dfrom_int, dgt, dlt, dmul, dneg, dpow, dsqrt, dsub, dto_f32,
)
from sequence.opt_torch_body import torch_beta_power

comptime _FOUR = UInt64(0x4010000000000000)
comptime _FIVE = UInt64(0x4014000000000000)
#: torch's NAdam schedule: mu_t = beta1 (1 - 0.5 * 0.96^(t momentum_decay))
comptime _NADAM_BASE = bitcast[DType.uint64](Float64(0.96))


@always_inline
def torch_beta_power64(base: D64, t: Int) -> D64:
    """base^t for a step count t >= 0 by squaring, `torch_beta_power`'s order in float64."""
    var acc = D64_ONE
    var b = base
    var e = t
    while e > 0:
        if (e & 1) != 0:
            acc = dmul(acc, b)
        b = dmul(b, b)
        e = e >> 1
    return acc


@always_inline
def torch_radam_scalars(b1: Float32, b2: Float32, t: Int, lr: Float32) -> Tuple[Float32, Float32]:
    """(A, rectified) of RAdam's step t (one-based): bc1 = 1 - b1^t, bc2 = 1 - b2^t, rho_inf = 2 / (1 - b2) - 1,
    rho_t = rho_inf - 2 t b2^t / bc2; for rho_t > 5, rect = sqrt((rho_t - 4)(rho_t - 2) rho_inf / ((rho_inf - 4)
    (rho_inf - 2) rho_t)) and A = lr rect sqrt(bc2) / bc1 (the element body divides by sqrt(v) + eps), else A = lr /
    bc1 (the unadapted step). `rectified` is 1.0 or 0.0."""
    var beta2 = dfrom_f32(b2)
    var p2 = torch_beta_power64(beta2, t)
    var bc1 = dsub(D64_ONE, torch_beta_power64(dfrom_f32(b1), t))
    var bc2 = dsub(D64_ONE, p2)
    var rho_inf = dsub(ddiv(D64_TWO, dsub(D64_ONE, beta2)), D64_ONE)
    var rho_t = dsub(rho_inf, ddiv(dmul(dmul(D64_TWO, dfrom_int(t)), p2), bc2))
    var rate = dfrom_f32(lr)
    if dgt(rho_t, _FIVE):
        var num = dmul(dmul(dsub(rho_t, _FOUR), dsub(rho_t, D64_TWO)), rho_inf)
        var den = dmul(dmul(dsub(rho_inf, _FOUR), dsub(rho_inf, D64_TWO)), rho_t)
        var rect = dsqrt(ddiv(num, den))
        return (dto_f32(ddiv(dmul(dmul(rate, rect), dsqrt(bc2)), bc1)), Float32(1.0))
    return (dto_f32(ddiv(rate, bc1)), Float32(0.0))


@always_inline
def _nadam_mu(b1: D64, exponent: D64) -> D64:
    """beta1 (1 - 0.5 * 0.96^exponent)."""
    return dmul(b1, dsub(D64_ONE, dmul(D64_HALF, dpow(_NADAM_BASE, exponent))))


@always_inline
def torch_nadam_scalars(
    lr: Float32, b1: Float32, b2: Float32, momentum_decay: Float32, t: Int, mu_product: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
    """(f5, f6, f7, mu_product', beta1^t, beta2^t) of NAdam's step t (one-based): mu_t = beta1 (1 - 0.5 0.96^(t
    momentum_decay)), mu_{t+1} likewise; mu_product' = mu_product mu_t, torch's one running word (a float32 tensor of
    the state: a checkpoint carries it); f5 = 1 - beta2^t, f6 = -lr (1 - mu_t) / (1 - mu_product'), f7 = -lr mu_{t+1}
    / (1 - mu_product' mu_{t+1})."""
    var pw1 = torch_beta_power(b1, t)
    var pw2 = torch_beta_power(b2, t)
    var beta1 = dfrom_f32(b1)
    var decay = dfrom_f32(momentum_decay)
    var mu = _nadam_mu(beta1, dmul(dfrom_int(t), decay))
    var mu_next = _nadam_mu(beta1, dmul(dfrom_int(t + 1), decay))
    var product = ftz(identical_mul(mu_product, dto_f32(mu)))
    var mp = dfrom_f32(product)
    var down = dneg(dfrom_f32(lr))
    var f6 = dto_f32(ddiv(dmul(down, dsub(D64_ONE, mu)), dsub(D64_ONE, mp)))
    var f7 = dto_f32(ddiv(dmul(down, mu_next), dsub(D64_ONE, dmul(mp, mu_next))))
    return (Float32(1.0) - pw2, f6, f7, product, pw1, pw2)


@always_inline
def torch_adafactor_scalars(lr: Float32, beta2_decay: D64, t: Int) -> Tuple[Float32, Float32]:
    """(t^beta2_decay, min(lr, 1 / sqrt(t))) of Adafactor's step t (one-based), each rounded once to float32."""
    var count = dfrom_int(t)
    var step_size = ddiv(D64_ONE, dsqrt(count))
    var rate = dfrom_f32(lr)
    if dlt(rate, step_size):
        step_size = rate
    return (dto_f32(dpow(count, beta2_decay)), dto_f32(step_size))
