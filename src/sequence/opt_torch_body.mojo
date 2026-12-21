# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE ELEMENT BODY OF torch.optim.SGD, Adam AND AdamW (lane w605a, 2026-12-22; AGENTS.md "One body per operation").

Before this file the element update of these three optimizers was written twice: the standalone optimizer's
(training/checks/optimizer_oracle.mojo `adam_element_oracle` / `sgd_element_oracle`, training/IDENTICAL_OPTIMIZER_
CONTRACT.md seams O1 .. O14 and S1 .. S5) and the compiled fit's (sequence/ops.mojo op_opt's OPT_SGD / OPT_ADAM /
OPT_ADAMW arms). Both were PyTorch's update term by term (torch 2.14.1 torch/optim/adam.py `_single_tensor_adam`,
sgd.py `_single_tensor_sgd`): L2 weight decay added to the gradient (`grad.add(param, alpha=weight_decay)`), AdamW's
decoupled decay on the parameter (`param.mul_(1 - lr * weight_decay)`), the moments, the bias corrections as host
scalars (step_size = lr / (1 - beta1^t), sqrt(1 - beta2^t)), eps OUTSIDE the square root
(`exp_avg_sq.sqrt() / bias_correction2_sqrt + eps`), SGD's momentum buffer started as the first gradient itself
(`torch.clone(grad)`, no dampening on that step), dampening and nesterov after. They differed only in which product
of each moment's sum is fused: the fit's `fma(beta1, m, (1 - beta1) g)` and `fma(beta2, v, ((1 - beta2) g) g)`, the
contract's `fma(1 - beta1, g, beta1 m)` and `fma(1 - beta2, g g, beta2 v)` (SGD: `fma(mu, buf, (1 - damp) g)` against
`fma(1 - damp, g, mu buf)`). Neither is PyTorch's own rounding (its CPU kernels round `exp_avg.lerp_(grad, 1 - beta1)`
and `mul_(beta2).addcmul_(grad, grad, value=1 - beta2)` without a fused product, its CUDA foreach and fused kernels
otherwise), so PyTorch decides nothing between them; the contract's order is the one with the written seams, the
standalone optimizers' checks and fault arms, and the byte language model's trainer, so it is the one body. The
compiled fit, a bound optimizer's step in the model's library (sequence/model_live_step.mojo), the GradScaler's gated
step (autograd/amp_ops.mojo op_amp_step) and the standalone optimizers now compute the same element update.
BITS CHANGE for the compiled fit's SGD (momentum steps after the first), Adam and AdamW, on every column together.

A body takes typed values and has no load, store, launch or allocation: op_opt loads and stores, the oracle returns.
FAST is sequence/ops.mojo SEQ_FAST_FMA (`fast` on an Apple GPU: one fused multiply-add as every sequence `fma3`); the
standalone optimizers' oracle passes False (it is the identical contract)."""
from std.math import fma
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt


@always_inline
def _fused[FAST: Bool](a: Float32, b: Float32, c: Float32) -> Float32:
    """a b + c rounded once (the pinned fused multiply-add of the identical contract; FAST: std's)."""
    comptime if FAST:
        return ftz(fma(a, b, c))
    return ftz(identical_mul_add(a, b, c))


@always_inline
def torch_sgd_element[FAST: Bool](
    p_in: Float32, g_in: Float32, buf_in: Float32, buf_initialized: Bool, momentum: Float32, c_damp: Float32,
    weight_decay: Float32, nesterov: Bool, neg_lr: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """(p', buf', direction) of one element of torch.optim.SGD: contract 7.3, seams S1 .. S5. c_damp = 1 - dampening
    and neg_lr = -lr (host scalars); `buf_initialized` False: the buffer starts as this step's gradient."""
    var g = ftz(g_in)  # S1
    var p = ftz(p_in)  # S2
    if weight_decay != Float32(0.0):
        g = _fused[FAST](weight_decay, p, g)  # S3, FUSED
    var b = ftz(buf_in)
    if momentum != Float32(0.0):
        if not buf_initialized:
            b = g
        else:
            b = _fused[FAST](c_damp, g, ftz(identical_mul(momentum, b)))  # a PRODUCT, then FUSED
        if nesterov:
            g = _fused[FAST](momentum, b, g)  # 7.3c, FUSED
        else:
            g = b
    return (_fused[FAST](neg_lr, g, p), b, g)  # S5, FUSED


@always_inline
def torch_adam_element[FAST: Bool](
    p_in: Float32, g_in: Float32, m_in: Float32, v_in: Float32, adamw: Bool, weight_decay: Float32,
    decay_mul: Float32, beta1: Float32, c1: Float32, beta2: Float32, c2: Float32, rt_bc2: Float32, eps: Float32,
    step_size: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32]:
    """(p', m', v', denom, q) of one element of torch.optim.Adam / AdamW: contract 7.2, seams O1 .. O14. decay_mul
    = 1 - lr weight_decay (AdamW), c1 = 1 - beta1, c2 = 1 - beta2, rt_bc2 = sqrt(1 - beta2^t), step_size = lr /
    (1 - beta1^t): host scalars, each one rounding."""
    var g = ftz(g_in)  # O1
    var p = ftz(p_in)  # O2
    var mp = ftz(m_in)  # O3
    var vp = ftz(v_in)  # O3
    if weight_decay != Float32(0.0):
        if adamw:
            p = ftz(identical_mul(decay_mul, p))
        else:
            g = _fused[FAST](weight_decay, p, g)
    var m = _fused[FAST](c1, g, ftz(identical_mul(beta1, mp)))  # O5 PRODUCT, O6 FUSED
    var v = _fused[FAST](c2, ftz(identical_mul(g, g)), ftz(identical_mul(beta2, vp)))  # O7, O8 PRODUCTS, O9 FUSED
    var s = ftz(identical_sqrt(v))  # O10
    var sd = ftz(identical_div(s, rt_bc2))  # O11
    var dn = ftz(sd + eps)  # O12, eps OUTSIDE the sqrt
    var q = ftz(identical_div(m, dn))  # O13, a TRUE divide
    return (_fused[FAST](-step_size, q, p), m, v, dn, q)  # O14, FUSED
